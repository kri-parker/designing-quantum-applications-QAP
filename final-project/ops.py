"""Ops: the energy function and cost Hamiltonian of the QAP.

The problem: place n facilities at n locations so that the total
flow[i, j] * dist[p(i), p(j)], over every ordered pair (i, j), is as small
as possible. Flows and distances are divided by their largest value first,
so energies are scaled costs: cost = energy * max(dist) * max(flow) for a
valid assignment.

Two encodings (see encoding.py), each with penalties that make every
invalid bitstring cost more than the best valid one, so the ground state of
H_C is the cheapest assignment:

- One-hot: a QUBO, E(x) = x^T Q x + offset, turned into an Ising
  Hamiltonian with x_i = (1 - Z_i) / 2. Terms act on 1 or 2 qubits.
- Binary: a HOBO (higher-order binary optimization). The energy is a sum of
  one table per pair of facilities, over their two location numbers, plus a
  penalty for numbers that are not a location. Each table becomes Z terms on
  that pair's 2 * ceil(log2 n) qubits through a Walsh-Hadamard transform.

``make_encoding`` returns either one behind the same interface.
"""

import json
from collections import defaultdict
from pathlib import Path

import itertools
import numpy as np
from encoding import ENCODINGS, bits_per_facility
from qiskit.quantum_info import SparsePauliOp

MAX_EXACT_QUBITS = 25  # global_min checks every bitstring up to this size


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


def scale(dist, flow) -> tuple[np.ndarray, np.ndarray]:
    """Divide distances and flows by their largest value."""
    dist = np.asarray(dist, dtype=float)
    flow = np.asarray(flow, dtype=float)
    return dist / dist.max(), flow / flow.max()


def walsh_hadamard(values: np.ndarray) -> np.ndarray:
    """Walsh-Hadamard transform: out[S] = sum_z values[z] * (-1)^popcount(z & S).

    Z|b> = (-1)^b |b>, so a function g of bits equals
    sum_S (out[S] / len) * prod_{bit b in S} Z_b, its Pauli-Z expansion.
    """
    a = np.array(values, dtype=float).ravel()
    h = 1
    while h < len(a):
        pairs = a.reshape(-1, 2, h)  # middle axis: bit log2(h) of the index
        a = np.stack((pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]), axis=1)
        a = a.reshape(-1)
        h *= 2
    return a


def all_bitstrings(n_bits: int, block: int = 1 << 18):
    """Every bitstring of ``n_bits`` bits, as 0/1 rows in blocks, qubit 0 first."""
    for start in range(0, 2**n_bits, block):
        index = np.arange(start, min(start + block, 2**n_bits))
        yield ((index[:, None] >> np.arange(n_bits)) & 1).astype(float)


class OneHotQAP:
    """The QAP as a QUBO, n^2 qubits (see encoding.py).

    Attributes:
        name: "onehot".
        n, n_qubits: Facilities and qubits.
        penalty: Penalty weight, for the scaled costs.
        Q, offset: The QUBO, upper triangular.
    """

    name = "onehot"

    def __init__(self, dist, flow, penalty: float | None = None):
        dist, flow = scale(dist, flow)
        self.n = len(flow)
        self.n_qubits = self.n**2
        self.penalty = (
            float(penalty) if penalty is not None else default_penalty(dist, flow)
        )
        self.Q, self.offset = scaled_qubo(dist, flow, self.penalty)

    def hamiltonian(self) -> SparsePauliOp:
        """Ising Hamiltonian H_C with the same energies as the QUBO."""
        return qubo_to_ising(self.Q, self.offset)

    def energies(self, x: np.ndarray) -> np.ndarray:
        """Energy of each row of 0/1 bits, qubit 0 first."""
        return np.sum((x @ self.Q) * x, axis=1) + self.offset

    def valid(self, x: np.ndarray) -> np.ndarray:
        """Whether each row of bits is a permutation matrix."""
        grid = x.reshape(len(x), self.n, self.n)
        rows = np.all(grid.sum(axis=2) == 1, axis=1)
        return rows & np.all(grid.sum(axis=1) == 1, axis=1)

    def global_min(self) -> float:
        """Lowest energy over every bitstring, valid or not.

        Splits the bits into two halves, x = (l, r), so the energy is
        E(l) + E(r) + l^T C r and each block of it is one matrix product.
        """
        Q, a = self.Q, len(self.Q) // 2

        def half(q_block):
            size = len(q_block)
            x = ((np.arange(2**size)[:, None] >> np.arange(size)) & 1).astype(float)
            return x, np.sum((x @ q_block) * x, axis=1)

        left, e_left = half(Q[:a, :a])
        right, e_right = half(Q[a:, a:])
        cross = left @ (Q[:a, a:] + Q[a:, :a].T)
        best = np.inf
        for s in range(0, len(left), 256):  # in blocks, to limit memory
            block = e_left[s : s + 256, None] + e_right + cross[s : s + 256] @ right.T
            best = min(best, block.min())
        return float(best + self.offset)


def default_binary_penalty(n: int) -> float:
    """Penalty that makes every invalid binary bitstring cost more than an answer.

    After scaling, every flow and distance is at most 1, so one facility adds
    at most 2 * (n - 1) to the cost: its pairs, counted in both directions.
    Moving a facility off a shared or unused location number removes at least
    one penalty and adds at most that much, so any penalty above 2 * (n - 1)
    keeps the cheapest valid assignment as the ground state.
    """
    return 2.0 * n


class BinaryQAP:
    """The QAP as a HOBO, n * ceil(log2 n) qubits (see encoding.py).

    The energy of location numbers c is

        sum over i < j of pair[i, j][c_i, c_j]  +  sum over i of unused[c_i]

    pair[i, j][k, l] = flow[i, j] * dist[k, l] + flow[j, i] * dist[l, k],
    plus the penalty when k = l (two facilities share a location number).
    unused[k] is the penalty for k >= n, a number that is not a location;
    those numbers have no distance, so they add no cost.

    Attributes:
        name: "binary".
        n, m, n_qubits: Facilities, bits per facility, and qubits.
        penalty: Penalty weight, for the scaled costs.
    """

    name = "binary"

    def __init__(self, dist, flow, penalty: float | None = None):
        dist, flow = scale(dist, flow)
        self.n = n = len(flow)
        self.m = m = bits_per_facility(n)
        self.n_qubits = n * m
        self.penalty = (
            float(penalty) if penalty is not None else default_binary_penalty(n)
        )
        size = 2**m
        padded = np.zeros((size, size))  # numbers >= n are not locations
        padded[:n, :n] = dist
        self.pair = {}
        for i, j in itertools.combinations(range(n), 2):
            table = flow[i, j] * padded + flow[j, i] * padded.T
            table[np.diag_indices(size)] += self.penalty
            self.pair[i, j] = table
        self.unused = np.where(np.arange(size) >= n, self.penalty, 0.0)

    def qubits(self, i: int) -> list[int]:
        """Qubits of facility i, lowest bit first."""
        return list(range(i * self.m, (i + 1) * self.m))

    def codes(self, x: np.ndarray) -> np.ndarray:
        """Location number of every facility, one row per row of bits."""
        rows = x.reshape(len(x), self.n, self.m).astype(int)
        return rows @ (1 << np.arange(self.m))

    def energies(self, x: np.ndarray) -> np.ndarray:
        """Energy of each row of 0/1 bits, qubit 0 first."""
        c = self.codes(x)
        energy = self.unused[c].sum(axis=1)
        for (i, j), table in self.pair.items():
            energy += table[c[:, i], c[:, j]]
        return energy

    def valid(self, x: np.ndarray) -> np.ndarray:
        """Whether each row holds n different location numbers below n."""
        c = np.sort(self.codes(x), axis=1)
        return (c[:, -1] < self.n) & np.all(np.diff(c, axis=1) != 0, axis=1)

    def hamiltonian(self) -> SparsePauliOp:
        """H_C as a sum of Z terms with the same energies as ``energies``."""
        terms = defaultdict(float)

        def add(table: np.ndarray, qubits: list[int]) -> None:
            # Bit b of the table's flat index is qubit qubits[b].
            coeffs = walsh_hadamard(table) / table.size
            for subset, coeff in enumerate(coeffs):
                on = tuple(q for b, q in enumerate(qubits) if subset >> b & 1)
                terms[on] += coeff

        for i in range(self.n):
            add(self.unused, self.qubits(i))
        for (i, j), table in self.pair.items():
            # Flat index c_i + 2^m * c_j, so facility i holds the low bits.
            add(table.T, self.qubits(i) + self.qubits(j))
        return SparsePauliOp.from_sparse_list(
            [("Z" * len(q), list(q), c) for q, c in terms.items() if abs(c) > 1e-12],
            num_qubits=self.n_qubits,
        ).simplify()

    def global_min(self) -> float:
        """Lowest energy over every bitstring, valid or not."""
        return float(min(self.energies(x).min() for x in all_bitstrings(self.n_qubits)))


def make_encoding(name: str, dist, flow, penalty: float | None = None):
    """The QAP in the named encoding, scaled, with its default penalty.

    Args:
        name: "binary" or "onehot".
        dist: Distance matrix.
        flow: Flow matrix.
        penalty: Penalty weight for the scaled costs, or None for the
            encoding's default.

    Returns:
        A ``BinaryQAP`` or ``OneHotQAP``. Both have hamiltonian(),
        energies(x), valid(x) and global_min().
    """
    if name == "binary":
        return BinaryQAP(dist, flow, penalty)
    if name == "onehot":
        return OneHotQAP(dist, flow, penalty)
    raise ValueError(f"unknown encoding {name!r}, use one of {ENCODINGS}")
