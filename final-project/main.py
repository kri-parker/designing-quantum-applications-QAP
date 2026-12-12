"""Solve a quadratic assignment problem (QAP) with QAOA.

    python final-project/main.py input.json --backend=ibm_xxx

The input is a JSON file with "distances" and "flows" matrices (see
example_input.json). The script runs QAOA to find a cheap valid assignment
of facilities to locations, saves the results to results/, and prints the
valid assignments from the final sampling, ranked by cost. To plot a run,
use plot_history.py.

--encoding picks how a bitstring holds an assignment (see encoding.py):
binary (the default) uses n * ceil(log2 n) qubits, onehot uses n^2.
Results are saved as results/<input>_<backend>_<encoding>.json, with
_spsa added for --optimizer=spsa and _cvar<ALPHA> (e.g. _cvar0.1) for
--cvar below 1. An earlier file is never overwritten:
later runs get _2, _3, ... on the end.

Without --backend the circuit runs on the Aer simulator, which takes up to
22 qubits: 7 facilities with binary, 4 with one-hot.

With --brute_force, QAOA is skipped and every one of the n! assignments is
checked classically, which gives the exact optimum to compare against.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

from analysis import analyze
from encoding import ENCODINGS, n_qubits, total_cost
from execution import OPTIMIZERS, run
from ops import load_problem

RESULTS = Path(__file__).parent / "results"
MAX_SIM_QUBITS = 22  # largest circuit the Aer simulator runs in reasonable time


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
        "input", type=Path, help="JSON file with 'distances' and 'flows'."
    )
    parser.add_argument(
        "--backend", help="IBM backend name (default: Aer simulator)."
    )
    parser.add_argument(
        "--encoding",
        choices=ENCODINGS,
        default="binary",
        help="How a bitstring holds an assignment (default: binary).",
    )
    parser.add_argument("--reps", type=int, default=2, help="QAOA layers.")
    parser.add_argument(
        "--starts",
        type=int,
        default=3,
        help="Random restarts of the optimizer.",
    )
    parser.add_argument(
        "--shots", type=int, default=4096, help="Shots per optimizer step."
    )
    parser.add_argument(
        "--maxiter", type=int, default=150, help="Most energy evaluations per restart."
    )
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZERS,
        default="cobyla",
        help="Classical optimizer (default: cobyla). spsa copes better with noise.",
    )
    parser.add_argument(
        "--transpile_trials",
        "--transpile-trials",
        type=int,
        default=5,
        help="Transpiler seeds tried per synthesis method; the circuit with "
        "the fewest two-qubit gates is used (default: 5).",
    )
    parser.add_argument(
        "--truncate",
        type=float,
        default=0.0,
        metavar="FRACTION",
        help="Leave H_C terms smaller than FRACTION of the largest out of the "
        "circuit, for fewer gates (e.g. 0.005). Energies stay exact (default: 0).",
    )
    parser.add_argument(
        "--cvar",
        type=float,
        default=1.0,
        metavar="ALPHA",
        help="Minimize the average energy of the cheapest ALPHA of the shots "
        "(CVaR), e.g. 0.1. 1 minimizes the plain average <H> (default: 1).",
    )
    parser.add_argument(
        "--seed", type=int, default=3, help="Seed for the random starting angles."
    )
    parser.add_argument("--top", type=int, default=10, help="Assignments to list.")
    parser.add_argument(
        "--ping",
        type=int,
        default=60,
        metavar="SECONDS",
        help="Seconds between job status updates on hardware (default: 60).",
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
    if args.transpile_trials < 1:
        parser.error("--transpile_trials must be at least 1")
    if not 0 <= args.truncate < 1:
        parser.error("--truncate must be at least 0 and below 1")
    if not 0 < args.cvar <= 1:
        parser.error("--cvar must be above 0 and at most 1")

    try:
        dist, flow = load_problem(args.input)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f"could not read {args.input}: {exc}")

    if args.brute_force:
        print(f"{len(flow)} facilities")
        brute_force(dist, flow, args.top)
        return 0

    qubits = n_qubits(len(flow), args.encoding)
    print(f"{len(flow)} facilities, {args.encoding} encoding, need {qubits} qubits")
    if args.backend is None and qubits > MAX_SIM_QUBITS:
        parser.error(
            f"{qubits} qubits is too many for the simulator; "
            "use fewer facilities or --backend"
        )

    data = run(
        flow,
        dist,
        backend_name=args.backend,
        reps=args.reps,
        starts=args.starts,
        shots=args.shots,
        maxiter=args.maxiter,
        seed=args.seed,
        ping=args.ping,
        encoding=args.encoding,
        optimizer=args.optimizer,
        transpile_trials=args.transpile_trials,
        truncate_fraction=args.truncate,
        cvar_alpha=args.cvar,
    )

    RESULTS.mkdir(exist_ok=True)
    name = f"{args.input.stem}_{data['backend']}_{args.encoding}"
    if args.optimizer != "cobyla":
        name += f"_{args.optimizer}"
    if args.cvar < 1:
        name += f"_cvar{args.cvar:g}"
    path = RESULTS / f"{name}.json"
    number = 2
    while path.exists():  # never overwrite an earlier run: add _2, _3, ...
        path = RESULTS / f"{name}_{number}.json"
        number += 1
    path.write_text(json.dumps(data, indent=2))
    analyze(data, args.top)
    print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())