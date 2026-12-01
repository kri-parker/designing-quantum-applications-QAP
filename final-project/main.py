"""Entry point for the QAP

    python final-project/main.py input.json --backend=ibm_xxx

The input is a JSON file with distances and flows (see example).
 The script runs QAOA to find a cheap solutions that is valid.
It prints the sampled tours ranked by cost and saves a figure with the best tour and the tour spectrum.

Without --backend the circuit runs on the Aer simulator. A problem with n
facilities uses n^2 qubits, so the simulator handles up to 4 cities.

With --brute_force, QAOA is skipped and every one of the n! assignments is
checked classically, which gives the exact optimum to compare against.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

from analysis import analyze
from encoding import n_qubits, total_cost
from execution import run
from ops import load_problem

RESULTS = Path(__file__).parent / "results"
MAX_SIM_QUBITS = 22


def brute_force(dist, flow, top: int = 10) -> list[tuple[list[int], float]]:
    """Exact QAP solution by checking every assignment.

    Args:
        dist: Distance matrix.
        flow: Flow matrix.
        top: Number of assignments to print.

    Returns:
        Every (assignment, cost) pair, cheapest first. assignment[i] is the
        location of facility i.
    """
    n = len(flow)
    ranked = sorted(
        ((list(p), total_cost(p, dist, flow)) for p in itertools.permutations(range(n))),
        key=lambda r: r[1],
    )
    print(f"\nBrute force: checked all {len(ranked)} assignments\n")
    print(f"{'rank':>4}  {'cost':>9}  assignment (facility -> location)")
    for k, (p, c) in enumerate(ranked[:top], start=1):
        print(f"{k:>4}  {c:>9.2f}  {p}")
    if len(ranked) > top:
        print(f"... {len(ranked) - top} more (use --top to show more)")
    return ranked


def main() -> int:
    """Parse the command line, run QAOA, and save the results.

    Returns:
        Exit status, 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "input", type=Path, help="JSON file with 'flow' and 'distances'."
    )
    parser.add_argument(
        "--backend", help="IBM backend name (default: Aer simulator)."
    )
    parser.add_argument("--reps", type=int, default=2, help="QAOA layers.")
    parser.add_argument(
        "--starts",
        type=int,
        default=3,
        help="Random restarts of the optimizer.",
    )
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--maxiter", type=int, default=150)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--top", type=int, default=10, help="Combinations to list.")
    parser.add_argument(
        "--ping",
        type=int,
        default=60,
        metavar="SECONDS",
        help="Seconds between job status updates on hardware (default: 60).",
    )
    parser.add_argument(
        "--track_samples",
        "--track-samples",
        action="store_true",
        help="Also save the best sample at every optimizer step, for "
        "plot_history.py. Adds one job per restart, with --shots shots for "
        "every step, so it uses more QPU time on hardware.",
    )
    parser.add_argument(
        "--brute_force",
        "--brute-force",
        action="store_true",
        help="Solve exactly by checking every assignment instead of running QAOA.",
    )
    args = parser.parse_args()
    if args.ping < 1:
        parser.error("--ping must be at least 1 second")

    try:
        dist, flow = load_problem(args.input)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"could not read {args.input}: {exc}")

    if args.brute_force:
        print(f"{len(flow)} facilities")
        brute_force(dist, flow, args.top)
        return 0

    qubits = n_qubits(len(flow))
    print(f"{len(flow)} facilities, need {qubits} qubits")
    if args.backend is None and qubits > MAX_SIM_QUBITS:
        parser.error(
            f"{qubits} qubits is too many for the simulator; "
            "use fewer facilities or --backend"
        )

    data = run(
        flow,
        dist,
        args.backend,
        args.reps,
        args.starts,
        args.shots,
        args.maxiter,
        args.seed,
        args.track_samples,
        args.ping,
    )

    RESULTS.mkdir(exist_ok=True)
    stem = RESULTS / f"{args.input.stem}_{data['backend']}"
    stem.with_suffix(".json").write_text(json.dumps(data, indent=2))
    analyze(data, stem.with_suffix(".png"), args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())