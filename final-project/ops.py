"""Ops: build the Hamiltonian for the traveling salesman example.

The problem: visit every city once and return to the start, as cheaply as
possible. We write it as a QUBO (quadratic unconstrained binary optimization)

    minimize  E(x) = x^T Q x + offset,   x_i in {0, 1}

and convert it to an Ising Hamiltonian with x_i = (1 - Z_i) / 2, so the
ground state of H is the cheapest tour.

Binary variables (see encoding.py): x[c, t] = 1 means city c is at position
t. City 0 is fixed at position 0. A tour is a loop with no natural starting
point, so fixing one city removes rotated copies of the same tour and saves
qubits. Four cities leave 3 x 3 = 9 variables.

The input is a table of travel costs, d[a, b] = cost of going from city a to
city b. The table does not have to be symmetric.
"""

import json
from pathlib import Path

import itertools
import numpy as np
from qiskit.quantum_info import SparsePauliOp


def load_problem(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a problem file of the form {"distances": [[...]], "flows": [[...]]}.

    Args:
        path: Path of the JSON file.

    Returns:
        (distances, flows): distance and flow matricies

    Raises:
        ValueError: If the distance and flow matrices is not square with one row facility
            or there are fewer than 3 facility.
    """
    data = json.loads(Path(path).read_text())
    distances, flows = np.array(data["distances"], dtype=float), np.array(data["flows"], dtype=float)
    if flows.shape != (len(flows), len(flows)):
        raise ValueError(
            f"flows matrix must be sqaure"
        )
    if distances.shape != (len(distances), len(distances)):
        raise ValueError(
            f"distances matrix must be sqaure"
        )
    if len(distances) < 3:
        raise ValueError("need at least 3 facilities")
    return distances, flows


def var(city: int, pos: int, n: int) -> int:
    """Qubit index of the bit x[city, pos].

    Args:
        city: City, 1 to n .
        pos: Step of the tour, 1 to n .
        n: Number of cities.

    Returns:
        The qubit index.
    """
    return (city - 1) * (n - 1) + (pos - 1)


def QAP_qubo(dist: np.ndarray,flow: np.ndarray, penalty: float) -> tuple[np.ndarray, float]:
    """QUBO matrix of the QAP.

    Total cost: sum d(a,b)*flow(a,b) for facility at location a and b

    Penalty: for each city, A * (1 - sum_t x[c,t])^2 is zero only if the city
    is visited exactly once. For each step, A * (1 - sum_c x[c,t])^2 is zero
    only if exactly one city is there.

    Args:
        dist: Cost matrix, dist[a, b] = cost of going from city a to city b.
        penalty: Penalty weight A.

    Returns:
        (Q, offset) with Q upper triangular, so E(x) = x^T Q x + offset.
    """
    n = len(flow)
    v = lambda i, k: i * n + k          # flatten (facility, location) -> index
    Q = np.zeros((n * n, n * n))

    # Objective: flow * distance
    for i, j, k, l in itertools.product(range(n), repeat=4):
        if i != j and k != l:
            Q[v(i, k), v(j, l)] += flow[i][j] * dist[k][l]

    # Penalties: one location per facility, one facility per location
    for i in range(n):
        for k in range(n):
            Q[v(i, k), v(i, k)] -= 2 * penalty          # -P from the row, -P from the column
            for m in range(n):
                if m != k:
                    Q[v(i, k), v(i, m)] += penalty      # same facility, two locations
                if m != i:
                    Q[v(i, k), v(m, k)] += penalty      # same location, two facilities
    return Q, 2*n*penalty


def qubo_to_ising(Q: np.ndarray, offset: float) -> SparsePauliOp:
    """Substitute x = (1 - Z) / 2 to turn a QUBO into an Ising Hamiltonian.

        x_i       -> (1 - Z_i) / 2
        x_i x_j   -> (1 - Z_i - Z_j + Z_i Z_j) / 4

    Args:
        Q: Upper-triangular QUBO matrix.
        offset: Constant term of the QUBO.

    Returns:
        sum h_i Z_i + sum J_ij Z_i Z_j + const as a sum of Pauli strings.
    """
    n = len(Q)
    h, const, terms = np.zeros(n), offset, []
    for i in range(n):
        h[i] -= Q[i, i] / 2
        const += Q[i, i] / 2
        for j in range(i + 1, n):
            if Q[i, j]:
                h[i] -= Q[i, j] / 4
                h[j] -= Q[i, j] / 4
                const += Q[i, j] / 4
                terms.append((_z_label(n, i, j), Q[i, j] / 4))
    terms += [(_z_label(n, i), h[i]) for i in range(n) if h[i]]
    terms.append(("I" * n, const))
    return SparsePauliOp.from_list(terms).simplify()


def _z_label(n: int, *qubits: int) -> str:
    """Pauli label with Z on the given qubits and I elsewhere.

    Args:
        n: Total number of qubits.
        *qubits: Qubits that get a Z.

    Returns:
        The label in Qiskit order, qubit 0 on the right.
    """
    label = ["I"] * n
    for q in qubits:
        label[q] = "Z"
    # Qiskit labels put qubit 0 on the right, so reverse.
    return "".join(reversed(label))


def default_penalty(dist: np.ndarray, flow : np.ndarray) -> float:
    """Penalty weight large enough that breaking a rule never pays.

    Args:
        dist: Cost matrix.

    Returns:
        Twice the longest leg.
    """
    return 2 * float(dist.max()) * float(flow.max())


def scaled_qubo(
    dist: np.ndarray, flow: np.ndarray, penalty: float | None = None
) -> tuple[np.ndarray, float]:
    """QUBO of the scaled problem, the one ``build_hamiltonian`` converts.

    Args:
        dist: Distance matrix.
        flow: Flow matrix.
        penalty: Penalty weight for the scaled costs, or None for
            ``default_penalty``.

    Returns:
        (Q, offset) with Q upper triangular, so E(x) = x^T Q x + offset.
    """
    dist = np.asarray(dist) / np.max(dist)
    flow = np.asarray(flow) / np.max(flow)
    penalty = penalty if penalty is not None else default_penalty(dist,flow)
    Q, offset = QAP_qubo(dist, flow, penalty)
    return np.triu(Q) + np.triu(Q.T, 1), offset


def build_hamiltonian(
    dist: np.ndarray, flow: np.ndarray, penalty: float | None = None
) -> SparsePauliOp:
    """Cost Hamiltonian for a cost matrix.

    Costs are divided by the longest leg first. That only rescales the
    energies and leaves the ranking of tours unchanged, but it keeps the QAOA
    angles in a sensible range whatever units the costs use.

    Args:
        dist: Cost matrix.
        penalty: Penalty weight for the scaled costs, or None for
            ``default_penalty``.

    Returns:
        The Ising Hamiltonian H_C.
    """
    return qubo_to_ising(*scaled_qubo(dist, flow, penalty))


def qubo_energy(bits: str, dist: np.ndarray,flow: np.ndarray, penalty: float) -> float:
    """Classical QUBO energy of a bitstring.

    It equals the diagonal entry of H for the same bitstring when ``dist`` is
    scaled the same way, which makes it a check on the Hamiltonian.

    Args:
        bits: Bitstring in qubit order.
        dist: Distance matrix.
        flow: Flow matrix
        penalty: Penalty weight.

    Returns:
        The energy E(x).
    """
    x = np.array([int(b) for b in bits], dtype=float)
    Q, offset = QAP_qubo(dist,flow, penalty)
    return float(x @ Q @ x + offset)
