"""Encoding: how a bitstring holds an assignment, and the QAOA ansatz.

assignment[i] is the location of facility i. It is stored one-hot in n^2
qubits: qubit i * n + k is 1 when facility i is at location k. The bits form
an n x n permutation matrix, so a valid answer has exactly one 1 in every row
and every column.

Bitstrings here are in qubit order, qubit 0 first. Qiskit's counts keys put
qubit 0 last; ``bits_from_key`` converts them.
"""

from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp


def n_qubits(n_facilities: int) -> int:
    """Number of qubits needed to represent an assignment.

    Args:
        n_facilities: Number of facilities n.

    Returns:
        n^2.
    """
    return n_facilities**2


def bits_from_key(key: str) -> str:
    """Convert a Qiskit counts key, with qubit 0 rightmost, to qubit order.

    Args:
        key: Bitstring from ``get_counts``.

    Returns:
        The bitstring with qubit 0 first.
    """
    return key.replace(" ", "")[::-1]


def decode_ans(bits: str, n_facilities: int) -> list[int] | None:
    """Assignment from a bitstring.

    Args:
        bits: Bitstring in qubit order, qubit 0 first.
        n_facilities: Number of facilities n.

    Returns:
        assignment[i] = location of facility i, or None if the bits are not
        a valid assignment.
    """
    n = n_facilities
    grid = [[int(bits[i * n + k]) for k in range(n)] for i in range(n)]
    one_location_each = all(sum(row) == 1 for row in grid)
    one_facility_each = all(sum(column) == 1 for column in zip(*grid))
    if not (one_location_each and one_facility_each):
        return None
    return [row.index(1) for row in grid]


def total_cost(p: list[int], dist, flow) -> float:
    """Total cost of an assignment, counting every ordered pair (i, j).

    Args:
        p: Assignment, p[i] = location of facility i.
        dist: Distance matrix, dist[a][b] = distance between locations a and b.
        flow: Flow matrix, flow[i][j] = flow between facilities i and j.

    Returns:
        sum over i, j of flow[i][j] * dist[p[i]][p[j]].
    """
    n = len(p)
    return sum(flow[i][j] * dist[p[i]][p[j]] for i in range(n) for j in range(n))


def build_ansatz(cost: SparsePauliOp, reps: int = 2) -> QAOAAnsatz:
    """QAOA ansatz with one beta and one gamma per layer.

    Each layer applies the cost Hamiltonian, then the X mixer. The circuit
    starts from Hadamards on every qubit.

    Args:
        cost: Cost Hamiltonian H_C.
        reps: Number of QAOA layers p.

    Returns:
        The QAOA circuit with 2 * reps symbolic angles, ordered
        beta_0..beta_(p-1), then gamma_0..gamma_(p-1).
    """
    return QAOAAnsatz(cost, reps=reps)
