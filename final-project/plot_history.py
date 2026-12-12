"""Plot the QAOA energy history from a results file.

    python final-project/plot_history.py results/example_input_aer_simulator.json

Draws one line per optimizer restart and marks two energies:

- the global minimum of H_C over every bitstring, valid or not
- the worst valid energy, which is the most expensive valid assignment

If the file has per-step samples, a second panel shows the lowest-energy
bitstring sampled at each step: filled if it is a valid assignment, hollow
if it is not. Runs that measure energy with the Sampler (the current code)
take these from the same shots as the average. Older runs made with
--track_samples sampled each step again after the run, so there they are
separate shots.

Both energies are computed from the flows and distances in the results file,
with the run's encoding and penalty (older files: one-hot and the default
penalty), so they line up with the history. They are not the costs from
total_cost: for a valid assignment, cost = energy * max(dist) * max(flow).
The global minimum checks every bitstring, so above ops.MAX_EXACT_QUBITS
qubits the best valid energy is marked instead.

With --random-baseline, dotted lines show what coin flips would score, so
a curve that sits on them carries no signal from the circuit:

- top panel: the average energy of uniformly random bitstrings, and, for
  runs on real hardware, of random bits with the same chance of a 1 on each
  qubit as the final counts. Hardware tends to read 0 more often, so the
  second line is the fairer bar there. On a simulator there is no such
  lean: the final counts' P(1) comes from the optimized state itself, so
  that line would hide real progress and is left out. Both are exact: H_C
  has only Z terms, and <Z> = 1 - 2 P(1) for an independent bit.
  For runs made with --cvar, dash-dotted lines also show the median CVaR
  (average of the cheapest alpha) of ``shots`` random bitstrings, which is
  what the top curve would score if the circuit were coin flips.
- bottom panel: the median best of ``shots`` uniformly random bitstrings,
  the best sample a step would find by chance, and on hardware the same
  for bits with the final counts' lean. The lean alone can improve the best
  sample (one-hot answers are mostly 0s), so on hardware a step only beats
  chance if it sits below the second line.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file
import matplotlib.pyplot as plt
import numpy as np
from encoding import bits_from_key
from execution import cvar
from generate_test_cases import all_costs
from matplotlib.ticker import LogLocator, NullLocator
from ops import MAX_EXACT_QUBITS, make_encoding, scale

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # color-blind-safe order
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#b4b2ab", "#e6e5e1", "#fcfcfb"


def reference_energies(
    dist, flow, encoding: str = "onehot", penalty: float | None = None
) -> tuple[float, float, bool]:
    """Energies to mark on the plot.

    Args:
        dist: Distance matrix.
        flow: Flow matrix.
        encoding: "onehot" or "binary".
        penalty: The run's penalty weight, or None for the default.

    Returns:
        (minimum, worst_valid, exact). ``exact`` is False when there are too
        many qubits to check every bitstring. The minimum is then only the
        best valid energy, and an invalid bitstring could be lower.
    """
    problem = make_encoding(encoding, dist, flow, penalty)

    # The penalty is zero for a valid assignment, so its energy is its cost.
    extremes = [(c.min(), c.max()) for _, c in all_costs(*scale(dist, flow))]
    best_valid = float(min(lo for lo, _ in extremes))
    worst_valid = float(max(hi for _, hi in extremes))

    if problem.n_qubits > MAX_EXACT_QUBITS:
        return best_valid, worst_valid, False
    return problem.global_min(), worst_valid, True


def is_simulator(backend: str) -> bool:
    """Whether a backend name is a simulator, like aer_simulator,
    qbraid:qbraid:sim:qir-sv or a fake_* IBM backend, rather than a QPU."""
    name = backend.lower()
    return "sim" in name or name.startswith("fake")


def random_baseline(data: dict, draws: int = 200, seed: int = 0) -> dict:
    """What random bitstrings would score on this run's problem.

    Args:
        data: Results file contents.
        draws: Random sets of ``shots`` bitstrings used for the best-sample
            median.
        seed: Seed for those draws, so the plot is the same every time.

    Returns:
        "uniform": average energy of uniformly random bits.
        "biased": average energy of independent bits with the final counts'
            P(1) on each qubit, or None if the file has no counts or the
            run was on a simulator.
        "best_of": median lowest energy among ``shots`` uniform bitstrings.
        "best_of_biased": the same with the final counts' P(1) on each
            qubit, or None when "biased" is None.
        "alpha": the run's CVaR fraction (1 if it minimized <H>).
        "cvar": median CVaR (average of the cheapest alpha) of ``shots``
            uniform bitstrings, or None if alpha is 1.
        "cvar_biased": the same with the final counts' P(1), or None.
        "valid_fraction": share of uniform bitstrings that are valid.
    """
    problem = make_encoding(
        data.get("encoding", "onehot"), data["dists"], data["flows"], data.get("penalty")
    )
    nq = problem.n_qubits
    h = problem.hamiltonian()
    # One row per Pauli term, True where it has a Z. Labels put qubit 0 last.
    has_z = np.array([[c == "Z" for c in label[::-1]] for label in h.paulis.to_labels()])
    coeffs = h.coeffs.real

    def mean_energy(p_one: np.ndarray) -> float:
        # Independent bits: <Z_a Z_b ...> = product of (1 - 2 P(1)).
        z = np.where(has_z, 1 - 2 * p_one, 1.0)
        return float(coeffs @ z.prod(axis=1))

    rng = np.random.default_rng(seed)
    shots = data["shots"]
    alpha = data.get("cvar_alpha", 1)  # older files minimized <H>

    def median_draws(p_one: np.ndarray) -> tuple[float, float]:
        # Draw ``draws`` sets of ``shots`` independent bitstrings with this
        # P(1) on each qubit. Return the median of each set's lowest energy,
        # and of each set's CVaR (the average of its cheapest alpha), which
        # is what a CVaR step would score if the circuit were coin flips.
        best, tail = [], []
        for _ in range(draws):
            e = problem.energies((rng.random((shots, nq)) < p_one).astype(float))
            best.append(e.min())
            tail.append(cvar(e, np.ones(shots), alpha))
        return float(np.median(best)), float(np.median(tail))

    uniform = np.full(nq, 0.5)
    best_of, tail = median_draws(uniform)  # first, so it never depends on the counts
    biased = best_of_biased = tail_biased = None
    counts = data.get("counts")
    if counts and not is_simulator(data["backend"]):
        weights = np.array(list(counts.values()), dtype=float)
        bits = np.array([[int(b) for b in bits_from_key(k)] for k in counts], dtype=float)
        p_one = weights @ bits / weights.sum()
        biased = mean_energy(p_one)
        best_of_biased, tail_biased = median_draws(p_one)

    return {
        "uniform": mean_energy(uniform),
        "biased": biased,
        "best_of": best_of,
        "best_of_biased": best_of_biased,
        # Only for CVaR runs, where the history is a CVaR, not an average.
        "alpha": alpha,
        "cvar": tail if alpha < 1 else None,
        "cvar_biased": tail_biased if alpha < 1 else None,
        "valid_fraction": math.factorial(problem.n) / 2**nq,
    }


def baseline_lines(rand: dict, shots: int) -> tuple[list[tuple], list[tuple]]:
    """Baseline lines for each panel, from ``random_baseline``.

    Each line is (energy, name, color, line style). Uniform random bits are
    black, bits with the final counts' lean gray. Averages are dotted and
    CVaRs dash-dotted.

    Returns:
        (top panel lines, bottom panel lines). The lean lines are only there
        for hardware runs, and the CVaR lines only for CVaR runs.
    """
    lean = "final P(1) per qubit"
    tail = f"Random CVaR({rand['alpha']:g}) of {shots}"
    top = [(rand["uniform"], "Random bits", INK, ":")]
    bottom = [(rand["best_of"], f"Random best of {shots}", INK, ":")]
    if rand["biased"] is not None:
        top.append((rand["biased"], f"Random bits, {lean}", MUTED, ":"))
    if rand["cvar"] is not None:
        top.append((rand["cvar"], tail, INK, "-."))
    if rand["cvar_biased"] is not None:
        top.append((rand["cvar_biased"], f"{tail}, {lean}", MUTED, "-."))
    if rand["best_of_biased"] is not None:
        bottom.append(
            (rand["best_of_biased"], f"Random best of {shots}, {lean}", MUTED, ":")
        )
    return top, bottom


def restart_styles(history: list[list[float]], best: int) -> list[dict]:
    """Line style of each restart, the same in both panels.

    Each restart gets its own color. With more than four, only the best one
    is colored and the rest are gray.
    """
    if len(history) <= len(COLORS):
        return [
            {"color": COLORS[k], "label": f"Start {k}", "zorder": 3}
            for k in range(len(history))
        ]
    styles = [{"color": MUTED, "label": None, "zorder": 2} for _ in history]
    styles[1 if best == 0 else 0]["label"] = "Other starts"
    styles[best] = {
        "color": COLORS[0],
        "label": f"Start {best} (best)",
        "zorder": 4,
    }
    return styles


def finish_panel(
    ax,
    energies: list[float],
    low: float,
    low_name: str,
    worst: float,
    log: bool,
    baselines: list[tuple] = (),
) -> None:
    """Mark the reference energies, then set the energy axis and the legend.

    ``baselines`` are (energy, name, color, line style) lines from
    ``baseline_lines``. They go in the legend only, since they can sit right
    next to the other lines.
    """
    for y, name, color, style in baselines:
        ax.axhline(y, color=color, lw=1.5, ls=style, zorder=1, label=f"{name}: {y:.2f}")
    energies = [*energies, *(line[0] for line in baselines)]
    # The two energies can be close together, so their labels sit in the right
    # margin, one above its line and one below.
    for y, name, dash, va in [
        (worst, "Worst valid", "--", "bottom"),
        (low, low_name, "-", "top"),
    ]:
        ax.axhline(y, color=INK, lw=1.5, ls=dash, zorder=1, label=name)
        ax.annotate(
            f"{name}: {y:.2f}",
            xy=(1, y),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va=va,
            color=INK,
            fontsize=9,
        )

    bottom, top = min(low, *energies), max(worst, *energies)
    if log:
        if bottom <= 0:
            raise ValueError("--log needs every energy to be above zero")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        ax.yaxis.set_major_formatter("{x:g}")  # 20, not 2 x 10^1
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        pad = 0.06 * (top - bottom) or 1.0
        ax.set_ylim(bottom - pad, top + pad)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)


def plot_samples(ax, samples: list[list[dict]], styles: list[dict]) -> None:
    """Draw the best sample at each step, filled if valid, hollow if not."""
    for records, style in zip(samples, styles):
        steps = np.arange(1, len(records) + 1)
        energy = np.array([r["energy"] for r in records])
        valid = np.array([r["valid"] for r in records], dtype=bool)
        look = {"color": style["color"], "zorder": style["zorder"]}
        ax.plot(steps, energy, lw=1, alpha=0.5, label=style["label"], **look)
        ax.plot(steps[valid], energy[valid], "o", ms=5, **look)
        ax.plot(steps[~valid], energy[~valid], "o", ms=5, mfc=SURFACE, **look)
    # Legend entries that explain the marker shapes.
    ax.plot([], [], "o", ms=5, color=INK, label="Valid")
    ax.plot([], [], "o", ms=5, color=INK, mfc=SURFACE, label="Invalid")


def plot(
    data: dict, title: str, out: Path, log: bool = False, baseline: bool = False
) -> None:
    """Draw the history with both reference energies and save it.

    With ``baseline``, also draw the random-bitstring energies from
    ``random_baseline``.
    """
    history, samples = data["history"], data.get("best_samples")
    rand = random_baseline(data) if baseline else None
    top_lines, bottom_lines = baseline_lines(rand, data["shots"]) if rand else ([], [])
    low, worst, exact = reference_energies(
        data["dists"],
        data["flows"],
        data.get("encoding", "onehot"),  # older files are all one-hot
        data.get("penalty"),  # older files used the default
    )
    low_name = "Global min" if exact else "Best valid"
    best = min(range(len(history)), key=lambda k: min(history[k]))
    styles = restart_styles(history, best)

    # The best samples get their own panel and scale, because they sit in a
    # narrow band far below the averages.
    fig, axes = plt.subplots(
        2 if samples else 1,
        1,
        figsize=(9, 8.5 if samples else 5),
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )
    fig.set_facecolor(SURFACE)
    ax = axes[0, 0]
    for energies, style in zip(history, styles):
        ax.plot(range(1, len(energies) + 1), energies, lw=2, **style)

    # Mark the lowest average energy any restart reached.
    i = int(np.argmin(history[best]))
    reached = history[best][i]
    ax.plot(
        i + 1,
        reached,
        "o",
        ms=9,
        mec=SURFACE,
        mew=2,
        color=styles[best]["color"],
        zorder=5,
        label=f"Lowest reached: {reached:.2f}",
    )
    ax.set_title(title, loc="left", color=INK)
    alpha = data.get("cvar_alpha", 1)  # older files minimized <H>
    if alpha < 1:  # history is the average of the cheapest alpha of the shots
        ax.set_ylabel(f"CVaR: mean of cheapest {alpha:.0%} of shots")
    else:
        ax.set_ylabel(r"$\langle H_C \rangle$ (scaled cost + penalties)")
    finish_panel(
        ax, [e for h in history for e in h], low, low_name, worst, log, top_lines
    )

    steps = [r for records in samples for r in records] if samples else []
    if samples:
        ax = axes[1, 0]
        plot_samples(ax, samples, styles)
        ax.set_title("Best single sample at each step", loc="left", color=INK)
        ax.set_ylabel("Energy of that sample")
        finish_panel(
            ax, [r["energy"] for r in steps], low, low_name, worst, log, bottom_lines
        )
    ax.set_xlim(left=0.5)
    ax.set_xlabel("Energy evaluation")
    fig.savefig(out, dpi=150)
    plt.close(fig)

    print_summary(low, low_name, exact, worst, reached, best, i, steps, rand)
    print(f"Saved {out}")


def print_summary(
    low: float,
    low_name: str,
    exact: bool,
    worst: float,
    reached: float,
    best: int,
    i: int,
    steps: list[dict],
    rand: dict | None,
) -> None:
    """Print the numbers behind the plot.

    Args:
        low, low_name, exact, worst: From ``reference_energies``.
        reached: Lowest average energy, reached by restart ``best`` at
            evaluation ``i + 1``.
        steps: Every per-step sample record, or [] if the file has none.
        rand: From ``random_baseline``, or None.
    """
    print(f"{low_name + ' energy:':<22}{low:.4f}")
    if not exact:
        print("  (too many qubits to check invalid bitstrings, which could be lower)")
    print(f"{'Worst valid energy:':<22}{worst:.4f}")
    print(f"{'Lowest average:':<22}{reached:.4f} (start {best}, evaluation {i + 1})")
    if steps:
        valid = sum(r["valid"] for r in steps)
        hits = sum(r["energy"] <= low + 1e-6 for r in steps)
        print(f"{'Best sample valid:':<22}{valid} of {len(steps)} steps")
        print(f"{low_name + ' sampled:':<22}{hits} of {len(steps)} steps")
        if all("valid_fraction" in r for r in steps):  # newer runs only
            any_valid = sum(r["valid_fraction"] > 0 for r in steps)
            shares = [r["valid_fraction"] for r in steps]
            print(f"{'Any valid sample:':<22}{any_valid} of {len(steps)} steps")
            print(f"{'Valid share of shots:':<22}{np.mean(shares):.4%} on average")
    else:
        print("No per-step samples in this file (it predates sample tracking)")
    if rand:
        print(f"{'Random average:':<22}{rand['uniform']:.4f}")
        if rand["biased"] is not None:
            print(f"{'  same P(1) as final:':<22}{rand['biased']:.4f}")
        if rand["cvar"] is not None:
            label = f"Random CVaR({rand['alpha']:g}):"
            print(f"{label:<22}{rand['cvar']:.4f} (median)")
        if rand["cvar_biased"] is not None:
            print(f"{'  same P(1) as final:':<22}{rand['cvar_biased']:.4f} (median)")
        print(f"{'Random best of shots:':<22}{rand['best_of']:.4f} (median)")
        if rand["best_of_biased"] is not None:
            print(f"{'  same P(1) as final:':<22}{rand['best_of_biased']:.4f} (median)")
        print(f"{'Random valid share:':<22}{rand['valid_fraction']:.4%}")


def main() -> None:
    """Parse the command line and make the plot."""
    parser = argparse.ArgumentParser(description="Plot a QAOA energy history.")
    parser.add_argument("results", type=Path, help="Results JSON from main.py.")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        help="Image to write (default: <results>_history.png beside the JSON).",
    )
    parser.add_argument("--log", action="store_true", help="Use a log energy axis.")
    parser.add_argument(
        "--random-baseline",
        action="store_true",
        help="Also mark what random bitstrings score, to show whether the "
        "circuit beats coin flips.",
    )
    args = parser.parse_args()

    try:
        data = json.loads(args.results.read_text())
    except (OSError, ValueError) as exc:
        parser.error(f"could not read {args.results}: {exc}")
    missing = [k for k in ("history", "flows", "dists") if not data.get(k)]
    if missing:
        parser.error(f"{args.results} has no {', '.join(missing)}")

    out = args.out or args.results.with_name(f"{args.results.stem}_history.png")
    try:
        encoding = data.get("encoding", "onehot")
        title = f"QAOA convergence: {args.results.stem} ({encoding} encoding)"
        plot(data, title, out, args.log, args.random_baseline)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
