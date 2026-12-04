"""Generate QAP test cases from 3 to 10 facilities, with their exact optima.

    python final-project/generate_test_cases.py

Writes test_cases/*.json in the same format as example_input.json, plus an
"optimum" entry found by checking every assignment. load_problem only reads
"distances" and "flows", so the extra keys don't get in the way.

Each case places n locations at random points on a 10 x 10 grid (distances
are straight-line, rounded to 0.1) and gives facility pairs integer flows
from 1 to 10, with about a third of the pairs having no flow at all. That
looks like a real layout problem: some facilities talk a lot, some not at
all, and nearby locations are cheap.

Costs use the same convention as encoding.total_cost: every ordered pair
(i, j) is counted, so each pair of facilities counts twice.

Edge cases, at sizes the simulator can run:
- n04_asymmetric: flows differ by direction (f[i][j] != f[j][i]).
- n04_all_tied: every distance is equal, so every assignment is optimal.
- n04_twin_facilities: two facilities have identical flows, so swapping
  them never changes the cost and the optimum is not unique.
"""

import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "test_cases"
SEED = 2026
SIZES = range(3, 11)


def euclidean_distances(n: int, rng) -> np.ndarray:
    """Distances between n distinct random points on a 10 x 10 integer grid."""
    cells = rng.choice(100, size=n, replace=False)
    pts = np.c_[cells // 10, cells % 10].astype(float)
    d = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
    return np.round(d, 1)


def sparse_flows(n: int, rng, p_zero: float = 1 / 3) -> np.ndarray:
    """Symmetric integer flows in 1..10, with about p_zero of pairs at 0."""
    f = rng.integers(1, 11, size=(n, n)).astype(float)
    f[rng.random((n, n)) < p_zero] = 0
    f = np.triu(f, 1)
    return f + f.T


def all_costs(dist: np.ndarray, flow: np.ndarray):
    """Cost of every assignment, in chunks so n = 10 (3.6M) fits in memory.

    Yields (perms, costs) with perms[r][i] = location of facility i.
    """
    n = len(flow)
    perms = itertools.permutations(range(n))
    while True:
        chunk = np.array(list(itertools.islice(perms, 200_000)), dtype=np.int8)
        if chunk.size == 0:
            return
        # dist[p[i], p[j]] for every i, j, then weight by flow[i, j].
        d = dist[chunk[:, :, None], chunk[:, None, :]]
        yield chunk, np.einsum("kij,ij->k", d, flow)


def solve(dist: np.ndarray, flow: np.ndarray) -> dict:
    """Exact optimum, how many assignments reach it, and the worst cost."""
    best, worst, count, best_perm = np.inf, -np.inf, 0, None
    for perms, costs in all_costs(dist, flow):
        costs = np.round(costs, 6)  # so equal costs compare equal despite rounding
        lo = costs.min()
        if lo < best:
            best, count = lo, 0
            best_perm = perms[int(np.argmin(costs))].tolist()
        if lo == best:
            count += int(np.sum(costs == best))
        worst = max(worst, costs.max())
    return {
        "cost": float(best),
        "assignment": best_perm,
        "num_optimal": count,
        "worst_cost": float(worst),
    }


def write_case(name: str, dist: np.ndarray, flow: np.ndarray, note: str) -> None:
    """Solve one case and save it as JSON."""
    n = len(flow)
    case = {
        "description": note,
        "n": n,
        "qubits": n * n,  # in the one-hot encoding; binary needs n * ceil(log2 n)
        "distances": dist.tolist(),
        "flows": flow.tolist(),
        "optimum": solve(dist, flow),
    }
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(case, indent=2))
    opt = case["optimum"]
    print(
        f"{path.name:<26} n={n:<2} qubits={n * n:<3} "
        f"optimum={opt['cost']:<8g} {opt['assignment']} "
        f"({opt['num_optimal']} optimal)"
    )


def main() -> None:
    """Write every test case."""
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    for n in SIZES:
        write_case(
            f"qap_n{n:02d}",
            euclidean_distances(n, rng),
            sparse_flows(n, rng),
            f"{n} facilities, random grid locations, sparse integer flows",
        )

    dist = euclidean_distances(4, rng)
    flow = rng.integers(0, 11, size=(4, 4)).astype(float)
    np.fill_diagonal(flow, 0)
    write_case(
        "qap_n04_asymmetric",
        dist,
        flow,
        "Flows depend on direction, f[i][j] != f[j][i]",
    )

    dist = np.ones((4, 4)) - np.eye(4)
    write_case(
        "qap_n04_all_tied",
        dist,
        sparse_flows(4, rng, p_zero=0),
        "All distances equal, so every assignment has the same cost",
    )

    flow = sparse_flows(4, rng, p_zero=0)
    flow[3, :2] = flow[:2, 3] = flow[2, :2]   # facility 3 copies facility 2
    write_case(
        "qap_n04_twin_facilities",
        euclidean_distances(4, rng),
        flow,
        "Facilities 2 and 3 have identical flows, so swapping them never "
        "changes the cost and there are at least 2 optima",
    )


if __name__ == "__main__":
    main()
