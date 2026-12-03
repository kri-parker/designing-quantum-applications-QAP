"""
Encoding: how a bitstring holds an assignment, and the QAOA ansatz.

assignment[i] is the location of facility i. Two encodings are supported:

One-hot ("onehot"), n^2 qubits: qubit i * n + k is 1 when facility i is at
location k. The bits form an n x n permutation matrix, so a valid answer has
exactly one 1 in every row and every column.

Binary ("binary"), n * m qubits with m = ceil(log2 n): facility i holds its
location as an m-bit number in qubits i * m to i * m + m - 1, lowest bit
first. Every facility always has exactly one location, so a valid answer
only needs every number to be below n and no two facilities to share one.
The cost becomes a higher-order (HOBO) function of the bits, see ops.py.
"""
import math

from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
import numpy as np

ENCODINGS = ("binary", "onehot")


def bits_per_facility(n_facilities: int) -> int:
    """Bits that hold one facility's location in the binary encoding.

    Args:
        n_facilities: Number of facilities n.

    Returns:
        ceil(log2 n), and at least 1.
    """
    return max(1, math.ceil(math.log2(n_facilities)))


def n_qubits(n_facilities: int, encoding: str = "onehot") -> int:
    """Number of qubits needed to represent an answer.

    Args:
        n_facilities: Number of facilities n.
        encoding: "onehot" or "binary".

    Returns:
        n^2 for one-hot, n * ceil(log2 n) for binary.
    """
    if encoding == "binary":
        return n_facilities * bits_per_facility(n_facilities)
    if encoding == "onehot":
        return n_facilities**2
    raise ValueError(f"unknown encoding {encoding!r}")


def bits_from_key(key: str) -> str:
    """Convert a Qiskit counts key, with qubit 0 rightmost, to qubit order.

    Args:
        key: Bitstring from ``get_counts``.

    Returns:
        The bitstring with qubit 0 first.
    """
    return key.replace(" ", "")[::-1]


def decode_ans(
    bits: str, n_facilities: int, encoding: str = "onehot"
) -> list[int] | None:
    """Assignment from a bitstring.

    Args:
        bits: Bitstring in qubit order, qubit 0 first.
        n_facilities: Number of facilities n.
        encoding: "onehot" or "binary", see the module docstring.

    Returns:
        assignment[i] = location of facility i, or None if the bits are not
        a valid assignment.
    """
    n = n_facilities
    if encoding == "binary":
        m = bits_per_facility(n)
        # Lowest bit first, so reverse each facility's bits before reading them.
        codes = [int(bits[i * m : (i + 1) * m][::-1], 2) for i in range(n)]
        if max(codes) >= n or len(set(codes)) != n:
            return None
        return codes
    if encoding != "onehot":
        raise ValueError(f"unknown encoding {encoding!r}")
    x = [[int(bits[i * n + k]) for k in range(n)] for i in range(n)]
    rows_ok = all(sum(row) == 1 for row in x)
    cols_ok = all(sum(col) == 1 for col in zip(*x))
    if not (rows_ok and cols_ok):
        return None
    return [row.index(1) for row in x]


def total_cost(p: list[int], dist, flow) -> float:
    """Total cost of an assignment, counting every ordered pair (i, j).

    Args:
        p: Assignment, p[i] = location of facility i.
        dist: Distance matrix, dist[a, b] = Distance between location A and location B.
        flow: Flow matrix, flow[a,b] = Flow between facilitiy A and facility B.

    Returns:
        The total cost.
    """
    return sum(flow[i][j] * dist[p[i]][p[j]] for i in range(len(p)) for j in range(len(p)))


def build_ansatz(cost: SparsePauliOp, reps: int = 2) -> QAOAAnsatz:
    """QAOA ansatz with one beta and one gamma per layer.

    Args:
        cost: Cost Hamiltonian H_C.
        reps: Number of QAOA layers p.

    Returns:
        The QAOA circuit with 2 * reps symbolic angles.
    """
    return QAOAAnsatz(cost, reps=reps)
