"""Ops: the energy function and cost Hamiltonian of the QAP.

The quadratic assignment problem (QAP): place n facilities at n locations,
one facility per location, so that the total cost

    sum over every ordered pair (i, j) of  flow[i, j] * dist[p(i), p(j)]

is as small as possible, where p(i) is the location of facility i. Flows and
distances are divided by their largest value first, so energies are scaled
costs: cost = energy * max(dist) * max(flow) for a valid assignment.

Two encodings (see encoding.py), each with penalties that make invalid
bitstrings cost more, so the ground state of H_C is the cheapest assignment:

- One-hot: a QUBO, E(x) = x^T Q x + offset, turned into an Ising
  Hamiltonian with x_i = (1 - Z_i) / 2. Terms act on 1 or 2 qubits.
- Binary: a HOBO (higher-order binary optimization). The energy is a sum of
  one table per pair of facilities, over their two location numbers, plus a
  penalty for numbers that are not a location. Each table becomes Z terms on
  that pair's 2 * ceil(log2 n) qubits through a Walsh-Hadamard transform.

``make_encoding`` returns either one behind the same interface:
hamiltonian(), energies(x), valid(x) and global_min().
"""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from encoding import ENCODINGS, bits_per_facility
from qiskit.quantum_info import SparsePauliOp

MAX_EXACT_QUBITS = 25  # global_min checks every bitstring up to this size


def load_problem(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a problem file of the form {"distances": [[...]], "flows": [[...]]}.

    Args:
        path: Path of the JSON file.

    Returns:
        (distances, flows) as square float arrays.

    Raises:
        ValueError: If either matrix is not square, or there are fewer than 3
            facilities.
    """
    data = json.loads(Path(path).read_text())
    distances = np.array(data["distances"], dtype=float)
    flows = np.array(data["flows"], dtype=float)
    for name, matrix in (("flows", flows), ("distances", distances)):
        if matrix.shape != (len(matrix), len(matrix)):
            raise ValueError(f"{name} matrix must be square")
    if len(distances) < 3:
        raise ValueError("need at least 3 facilities")
    return distances, flows


def scale(dist, flow) -> tuple[np.ndarray, np.ndarray]:
    """Divide distances and flows by their largest value.

    That only rescales every cost by the same factor, so the cheapest
    assignment stays the same, but it keeps the QAOA angles in a sensible
    range whatever units the input uses.
    """
    dist = np.asarray(dist, dtype=float)
    flow = np.asarray(flow, dtype=float)
    return dist / dist.max(), flow / flow.max()


def all_bitstrings(n_bits: int, block: int = 1 << 18):
    """Every bitstring of ``n_bits`` bits, as 0/1 rows in blocks, qubit 0 first."""
    for start in range(0, 2**n_bits, block):
        index = np.arange(start, min(start + block, 2**n_bits))
        yield ((index[:, None] >> np.arange(n_bits)) & 1).astype(float)


# ---------------------------------------------------------------------------
# One-hot encoding: a QUBO
# ---------------------------------------------------------------------------


def qap_qubo(dist: np.ndarray, flow: np.ndarray, penalty: float) -> tuple[np.ndarray, float]:
    """QUBO of the QAP in the one-hot encoding.

    Bit i * n + k is 1 when facility i is at location k (see encoding.py).

    Cost: facility i at location k and facility j at location l add
    flow[i, j] * dist[k, l].

    Penalties: P * (sum of a row - 1)^2 for every facility, so it has exactly
    one location, and P * (sum of a column - 1)^2 for every location, so it
    holds exactly one facility. Since x^2 = x for a bit, each square expands
    to -P on every bit in it, +2P on every pair of its bits, and +P as a
    constant.

    Args:
        dist: Distance matrix.
        flow: Flow matrix.
        penalty: Penalty weight P.

    Returns:
        (Q, offset), so E(x) = x^T Q x + offset. Q is not triangular: a pair
        of bits (a, b) appears in both Q[a, b] and Q[b, a]. ``fold_upper``
        moves it into the upper triangle, which ``qubo_to_ising`` expects.
    """
    n = len(flow)

    def index(facility: int, location: int) -> int:
        return facility * n + location

    Q = np.zeros((n * n, n * n))

    # Cost of every pair of placements.
    for i, j, k, l in itertools.product(range(n), repeat=4):
        if i != j and k != l:
            Q[index(i, k), index(j, l)] += flow[i, j] * dist[k, l]

    # Penalties. Each pair gets +P here twice, once as Q[a, b] and once as
    # Q[b, a], which adds up to the +2P of the expansion.
    for i in range(n):
        for k in range(n):
            Q[index(i, k), index(i, k)] -= 2 * penalty  # -P from its row, -P from its column
            for other in range(n):
                if other != k:  # same facility at two locations
                    Q[index(i, k), index(i, other)] += penalty
                if other != i:  # two facilities at the same location
                    Q[index(i, k), index(other, k)] += penalty

    offset = 2 * n * penalty  # the +P constant of each of the 2n squares
    return Q, offset


def fold_upper(Q: np.ndarray) -> np.ndarray:
    """Move every entry below the diagonal to its mirror above it.

    x^T Q x stays the same, since Q[a, b] and Q[b, a] multiply the same pair
    of bits.
    """
    return np.triu(Q) + np.triu(Q.T, 1)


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
    return "".join(reversed(label))  # Qiskit labels put qubit 0 on the right


def default_penalty(dist: np.ndarray, flow: np.ndarray) -> float:
    """Default one-hot penalty: twice the largest flow times the largest distance.

    After ``scale`` both maxima are 1, so this is 2.
    """
    return 2 * float(dist.max()) * float(flow.max())


class OneHotQAP:
    """The QAP as a QUBO, n^2 qubits (see encoding.py).

    Attributes:
        name: "onehot".
        n, n_qubits: Facilities and qubits.
        penalty: Penalty weight, for the scaled costs.
        Q, offset: The QUBO, with Q upper triangular.
    """

    name = "onehot"

    def __init__(self, dist, flow, penalty: float | None = None):
        dist, flow = scale(dist, flow)
        self.n = len(flow)
        self.n_qubits = self.n**2
        if penalty is None:
            penalty = default_penalty(dist, flow)
        self.penalty = float(penalty)
        Q, self.offset = qap_qubo(dist, flow, self.penalty)
        self.Q = fold_upper(Q)

    def hamiltonian(self) -> SparsePauliOp:
        """Ising Hamiltonian H_C with the same energies as the QUBO."""
        return qubo_to_ising(self.Q, self.offset)

    def energies(self, x: np.ndarray) -> np.ndarray:
        """Energy of each row of 0/1 bits, qubit 0 first."""
        return np.sum((x @ self.Q) * x, axis=1) + self.offset

    def valid(self, x: np.ndarray) -> np.ndarray:
        """Whether each row of bits is a permutation matrix."""
        grid = x.reshape(len(x), self.n, self.n)  # grid[row, facility, location]
        one_location_each = np.all(grid.sum(axis=2) == 1, axis=1)
        one_facility_each = np.all(grid.sum(axis=1) == 1, axis=1)
        return one_location_each & one_facility_each

    def global_min(self) -> float:
        """Lowest energy over every bitstring, valid or not.

        Splits the bits into two halves, x = (left, right), so that
        E(x) = E(left) + E(right) + left^T C right. Each half has at most
        2^13 bitstrings, and every combination is one matrix product.
        """
        Q, half = self.Q, len(self.Q) // 2

        def bits_and_energies(q_block):
            size = len(q_block)
            x = ((np.arange(2**size)[:, None] >> np.arange(size)) & 1).astype(float)
            return x, np.sum((x @ q_block) * x, axis=1)

        left, e_left = bits_and_energies(Q[:half, :half])
        right, e_right = bits_and_energies(Q[half:, half:])
        cross = left @ (Q[:half, half:] + Q[half:, :half].T)
        best = np.inf
        for s in range(0, len(left), 256):  # 256 left halves at a time, to limit memory
            block = e_left[s : s + 256, None] + e_right + cross[s : s + 256] @ right.T
            best = min(best, block.min())
        return float(best + self.offset)


# ---------------------------------------------------------------------------
# Binary encoding: a HOBO
# ---------------------------------------------------------------------------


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
        pair: The table of each pair of facilities, keyed by (i, j), i < j.
        unused: Penalty for each location number of one facility.
    """

    name = "binary"

    def __init__(self, dist, flow, penalty: float | None = None):
        dist, flow = scale(dist, flow)
        self.n = n = len(flow)
        self.m = m = bits_per_facility(n)
        self.n_qubits = n * m
        if penalty is None:
            penalty = default_binary_penalty(n)
        self.penalty = float(penalty)

        size = 2**m  # location numbers an m-bit register can hold
        padded = np.zeros((size, size))  # numbers >= n are not locations
        padded[:n, :n] = dist
        self.pair = {}
        for i, j in itertools.combinations(range(n), 2):
            table = flow[i, j] * padded + flow[j, i] * padded.T
            table[np.diag_indices(size)] += self.penalty  # i and j share a number
            self.pair[i, j] = table
        self.unused = np.where(np.arange(size) >= n, self.penalty, 0.0)

    def qubits(self, i: int) -> list[int]:
        """Qubits of facility i, lowest bit first."""
        return list(range(i * self.m, (i + 1) * self.m))

    def codes(self, x: np.ndarray) -> np.ndarray:
        """Location number of every facility, one row per row of bits."""
        rows = x.reshape(len(x), self.n, self.m).astype(int)
        return rows @ (1 << np.arange(self.m))  # bit b is worth 2^b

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
        all_locations = c[:, -1] < self.n
        all_different = np.all(np.diff(c, axis=1) != 0, axis=1)
        return all_locations & all_different

    def hamiltonian(self) -> SparsePauliOp:
        """H_C as a sum of Z terms with the same energies as ``energies``."""
        terms = defaultdict(float)  # qubits with a Z -> coefficient

        def add(table: np.ndarray, qubits: list[int]) -> None:
            # Bit b of the table's flat index is qubit qubits[b].
            coeffs = walsh_hadamard(table) / table.size
            for subset, coeff in enumerate(coeffs):
                on = tuple(q for b, q in enumerate(qubits) if subset >> b & 1)
                terms[on] += coeff

        for i in range(self.n):
            add(self.unused, self.qubits(i))
        for (i, j), table in self.pair.items():
            # Transposed, so the flat index is c_i + 2^m * c_j: facility i
            # holds the low bits.
            add(table.T, self.qubits(i) + self.qubits(j))
        return SparsePauliOp.from_sparse_list(
            [("Z" * len(q), list(q), c) for q, c in terms.items() if abs(c) > 1e-12],
            num_qubits=self.n_qubits,
        ).simplify()

    def global_min(self) -> float:
        """Lowest energy over every bitstring, valid or not."""
        return float(min(self.energies(x).min() for x in all_bitstrings(self.n_qubits)))


def truncate(hamiltonian: SparsePauliOp, fraction: float) -> SparsePauliOp:
    """H_C without its small terms, for a shallower circuit.

    Every term becomes gates in the cost layer, and a term on k qubits needs
    about 2 * (k - 1) two-qubit gates before routing. Many terms of the
    binary HOBO are tiny, so dropping them saves gates while changing the
    energies only a little. The penalty terms are the largest, so the
    cost-related terms go first: too large a fraction loses the cost.

    Args:
        hamiltonian: Z-only Hamiltonian.
        fraction: Drop terms whose |coefficient| is below this fraction of
            the largest one. 0 keeps every term.

    Returns:
        The Hamiltonian with only the kept terms (and the constant term).
    """
    coeffs = np.abs(hamiltonian.coeffs.real)
    constant = ~hamiltonian.paulis.z.any(axis=1)
    if fraction <= 0 or constant.all():
        return hamiltonian
    keep = constant | (coeffs >= fraction * coeffs[~constant].max())
    return hamiltonian[keep]


def diagonal(hamiltonian: SparsePauliOp) -> np.ndarray:
    """Energy of every bitstring under a Z-only Hamiltonian.

    Index x holds the energy of the bitstring with bit q of x on qubit q.
    """
    values = np.zeros(2**hamiltonian.num_qubits)
    for z, coeff in zip(hamiltonian.paulis.z, hamiltonian.coeffs.real):
        # A Z on each qubit in the mask; its energy is the WHT of the masks.
        mask = sum(1 << int(q) for q in np.flatnonzero(z))
        values[mask] += coeff
    return walsh_hadamard(values)


def optimum_rank(problem, hamiltonian: SparsePauliOp) -> int:
    """Where the cheapest assignment ranks under a (truncated) Hamiltonian.

    Checks every bitstring, so only use it for about 20 qubits or fewer.

    Args:
        problem: The encoded QAP, from ``make_encoding``.
        hamiltonian: Z-only Hamiltonian on the same qubits.

    Returns:
        1 if the truly cheapest valid assignment is still the lowest-energy
        valid one under ``hamiltonian``, 2 if one assignment beats it, etc.
    """
    x = np.concatenate(list(all_bitstrings(problem.n_qubits)))
    valid = problem.valid(x)
    exact = problem.energies(x)[valid]
    approx = diagonal(hamiltonian)[valid]
    return int((approx < approx[np.argmin(exact)] - 1e-9).sum()) + 1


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
