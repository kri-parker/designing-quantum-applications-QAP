"""Execution: run QAOA on the QAP and collect the results.

The variational loop:

    1. A classical optimizer (COBYLA or SPSA) proposes the QAOA angles (beta, gamma).
    2. The Sampler measures the circuit, and the average energy <H> is
       computed from those bitstrings with the encoding's energy function
       (the QUBO for one-hot, the HOBO for binary, see ops.py).
    3. The optimizer lowers <H> and goes back to step 1.

With a CVaR alpha below 1 (Barkoutsos et al., Quantum 4, 256, 2020), the
optimizer lowers the average of only the cheapest alpha of the shots
instead. Only the best sample is kept in the end, so this rewards the
circuit for making its best shots better and more likely, and the many
penalized invalid shots no longer dominate the objective.

H_C only has Z terms, so one set of measured bitstrings gives both the
average energy and the individual samples. Each step also records its best
sample and how many of its samples were valid, at no extra quantum cost.

Unlike IBM's Estimator, the Sampler does not correct for measurement errors,
so energies on hardware come from the raw counts.

Because the landscape has many local minima, the loop is restarted from a
few random points. The best angles found are then used to sample the circuit
once more, and those counts go to analysis.py.

Called from main.py. With no backend name it runs on the Aer simulator;
with one it runs on IBM hardware inside a single Session.
"""

import time
from functools import partial

import numpy as np
from encoding import build_ansatz
from ops import make_encoding, optimum_rank, truncate
from qiskit import ClassicalRegister
from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from scipy.optimize import OptimizeResult, minimize

OPTIMIZERS = ("cobyla", "spsa")

# Ways to turn the cost layer e^{-i gamma H_C} into gates. Every term of H_C
# is a product of Zs, so they all commute and can go in any order. Rustiq
# reorders them so neighbouring terms share CNOTs: on n = 5 binary it needs
# about 44% fewer two-qubit gates when any two qubits can interact. On IBM's
# heavy-hex layout the SWAPs added afterwards can undo that, so both are tried.
SYNTHESIS = {
    "default": None,
    "rustiq": HLSConfig(
        PauliEvolution=[("rustiq", {"preserve_order": False, "upto_phase": True})]
    ),
}


def spsa(fun, x0, maxiter: int, rng, c: float = 0.1, first_step: float = 0.2,
         calibration: int = 5) -> OptimizeResult:
    """Minimize a noisy function with SPSA (simultaneous perturbation).

    Each iteration nudges every angle by +c_k or -c_k at random, all at once,
    and measures the energy on both sides. The difference gives a gradient
    estimate for all angles from just 2 evaluations. The step sizes shrink on
    Spall's standard schedule, so shot noise averages out over many steps.

    maxiter counts energy evaluations, as COBYLA's does, so both optimizers
    get the same QPU budget: 2 * calibration evaluations set the step size,
    then each iteration uses 2, and 1 more measures the final angles.

    Args:
        fun: Function to minimize, here the measured energy <H>(theta).
        x0: Starting angles.
        maxiter: Most evaluations of ``fun``.
        rng: numpy Generator for the random perturbation directions.
        c: How far each angle is nudged in the first iteration, in radians.
        first_step: Roughly how far the first iteration moves each angle.
        calibration: Gradient estimates used to pick the step size.

    Returns:
        The final angles (x), their energy (fun) and counts, like ``minimize``.
    """
    alpha, gamma = 0.602, 0.101  # Spall's recommended decay exponents
    x = np.asarray(x0, dtype=float).copy()

    def gradient(x, ck):
        """Estimate of the gradient at x from 2 evaluations."""
        delta = rng.choice([-1.0, 1.0], size=x.size)
        diff = fun(x + ck * delta) - fun(x - ck * delta)
        return diff / (2 * ck) * delta  # dividing by +-1 is multiplying by it

    iterations = max(0, (maxiter - 2 * calibration - 1) // 2)
    A = 0.1 * iterations  # keeps the first few steps from being too large
    # Pick a so that the first step moves each angle by about first_step.
    g = np.mean([np.abs(gradient(x, c)).mean() for _ in range(calibration)])
    a = first_step * (A + 1) ** alpha / max(g, 1e-10)

    for k in range(iterations):
        x = x - a / (k + 1 + A) ** alpha * gradient(x, c / (k + 1) ** gamma)
    nfev = 2 * calibration + 2 * iterations + 1
    return OptimizeResult(x=x, fun=fun(x), nfev=nfev, nit=iterations)


def get_primitives(backend_name: str | None):
    """Create the backend, the Sampler and, on hardware, a Session.

    Args:
        backend_name: IBM backend name, or None for the Aer simulator.

    Returns:
        (backend, sampler, session). The session is None on the simulator.
    """
    if backend_name is None:
        return AerSimulator(), AerSampler(), None
    # Only hardware runs need qiskit_ibm_runtime and a saved IBM account.
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session

    backend = QiskitRuntimeService().backend(backend_name)
    # A Session keeps our place at the front of the queue for the whole loop.
    # Without it, every step (which needs the previous result) would wait in
    # line again.
    session = Session(backend=backend)
    return backend, SamplerV2(mode=session), session


def describe_job(job, backend) -> str:
    """One-line status of a hardware job.

    IBM does not report a job's place in line, only how many jobs are pending
    on the whole backend. That count can include this job, and it does not
    say how many jobs will run before it.

    Args:
        job: IBM Runtime job.
        backend: IBM backend the job runs on.

    Returns:
        The status, with the backend's pending job count if it is queued.
    """
    status = job.status()
    if status != "QUEUED":
        return str(status).lower()
    try:
        pending = backend.status().pending_jobs
    except Exception:  # the count is only informative, so never fail over it
        return "queued (number of pending jobs unavailable)"
    return f"queued, {pending} jobs pending on {backend.name}"


def wait_for_result(job, label: str, backend=None, ping: float = 60):
    """Wait for a job, printing its status every so often on hardware.

    If IBM can't be reached, it says so and keeps trying, because the job
    carries on without us. Failed and cancelled jobs still raise an error.

    Args:
        job: Job returned by a primitive's ``run``.
        label: What the job is for, shown in each status line.
        backend: IBM backend, or None on the simulator, which prints nothing.
        ping: Seconds between status lines. The first comes after at most 10.

    Returns:
        The job's result.
    """
    if backend is None:
        return job.result()
    from qiskit_ibm_runtime.api.exceptions import RequestsApiError
    from qiskit_ibm_runtime.exceptions import RuntimeJobTimeoutError
    from requests.exceptions import RequestException

    start = time.monotonic()
    delay = min(10, ping)
    while True:
        try:
            try:
                return job.result(timeout=delay)
            except RuntimeJobTimeoutError:  # not finished yet
                message = describe_job(job, backend)
        except (RequestsApiError, RequestException) as exc:
            # No reply (-1), timeouts, rate limits and server errors can clear
            # up by themselves. Anything else, like a missing job, will not.
            code = getattr(exc, "status_code", -1)
            if code not in (-1, 408, 429) and code < 500:
                raise
            message = "can't reach IBM, will keep trying"
            time.sleep(delay)
        waited = int(time.monotonic() - start)
        print(
            f"    [{time.strftime('%H:%M:%S')}] {label}: {message} "
            f"(waited {waited // 60}m {waited % 60:02d}s, job {job.job_id()})",
            flush=True,
        )
        delay = ping


def cvar(energies: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """Average energy of the lowest ``alpha`` fraction of the shots (CVaR).

    The shots are sorted by energy and the cheapest alpha of them averaged.
    If the cutoff falls inside a group of identical bitstrings, only the
    needed share of that group counts. alpha = 1 is the plain average <H>.

    Args:
        energies: Energy of each distinct bitstring.
        weights: How many shots gave each bitstring.
        alpha: Fraction of shots to keep, 0 < alpha <= 1.
    """
    order = np.argsort(energies)
    share = weights[order] / weights.sum()
    before = np.cumsum(share) - share  # share of shots cheaper than each one
    kept = np.clip(alpha - before, 0, share)  # how much of each falls under alpha
    return float(kept @ energies[order] / alpha)


def summarize_counts(counts: dict, problem, alpha: float = 1.0):
    """Objective and best sample of one set of counts.

    Args:
        counts: Counts from the Sampler, with qubit 0 rightmost in each key.
        problem: The encoded QAP, from ``ops.make_encoding``. Its energies
            equal H_C's, so the average is the <H> an Estimator would return.
        alpha: CVaR fraction. The objective is the average energy of the
            lowest alpha of the shots; 1 gives the plain average <H>.

    Returns:
        (objective, record). The record has the lowest-energy sample's bits
        in qubit order, its energy and whether it is valid, the fraction of
        all shots that were valid assignments, and the plain average <H>.
    """
    keys = list(counts)
    weights = np.array([counts[k] for k in keys], dtype=float)
    # One row of 0/1 per key, flipped so that column i is qubit i.
    raw = np.frombuffer("".join(keys).encode(), dtype=np.uint8)
    x = (raw.reshape(len(keys), problem.n_qubits) - ord("0"))[:, ::-1].astype(float)
    energies = problem.energies(x)
    valid = problem.valid(x)

    k = int(np.argmin(energies))
    record = {
        "bits": "".join(str(int(b)) for b in x[k]),
        "energy": float(energies[k]),
        "valid": bool(valid[k]),
        "valid_fraction": float(weights[valid].sum() / weights.sum()),
        # Kept even when optimizing CVaR, so runs can be compared on <H>.
        "mean_energy": float(weights @ energies / weights.sum()),
    }
    return cvar(energies, weights, alpha), record


def run_qaoa(
    sampler,
    circuit,
    problem,
    x0,
    shots: int,
    maxiter: int,
    label: str = "QAOA",
    wait=wait_for_result,
    optimizer: str = "cobyla",
    rng=None,
    alpha: float = 1.0,
):
    """Minimize <H>(theta), or its CVaR, with COBYLA or SPSA using the Sampler.

    Args:
        sampler: Sampler primitive.
        circuit: Transpiled QAOA circuit with measurements, angles symbolic.
        problem: The encoded QAP, from ``ops.make_encoding``.
        x0: Starting angles (beta, gamma) in radians.
        shots: Shots per step.
        maxiter: Maximum optimizer iterations.
        label: Name of this restart, shown in the job status lines.
        wait: Called as ``wait(job, label)`` to get a job's result.
        optimizer: "cobyla" or "spsa".
        rng: numpy Generator for SPSA's random directions.
        alpha: CVaR fraction, see ``summarize_counts``. 1 minimizes <H>.

    Returns:
        (optimizer result, objective at each step, angles at each step,
        sample record at each step from ``summarize_counts``).
    """
    history, thetas, samples = [], [], []

    def cost(theta):
        """Energy at the angles ``theta``, recorded with its samples."""
        job = sampler.run([(circuit, theta)], shots=shots)
        result = wait(job, f"{label}, step {len(history) + 1}")
        energy, record = summarize_counts(
            result[0].data.meas.get_counts(), problem, alpha
        )
        history.append(energy)
        thetas.append([float(t) for t in theta])
        samples.append(record)
        return energy

    if optimizer == "spsa":
        result = spsa(cost, x0, maxiter, rng)
    else:
        result = minimize(cost, x0, method="COBYLA", options={"maxiter": maxiter})
    return result, history, thetas, samples


def transpile_best(ansatz, backend, trials: int = 5):
    """Transpile several ways and keep the circuit with the fewest 2-qubit gates.

    The transpiler places and routes qubits with random trials, so different
    seeds give different circuits. Each synthesis method in SYNTHESIS is run
    with seeds 0..trials-1. Two-qubit gates cause most of the errors on
    hardware, so the fewest of those wins, and then the lowest depth.

    Args:
        ansatz: QAOA circuit with symbolic angles.
        backend: Backend to transpile for.
        trials: Seeds tried per synthesis method.

    Returns:
        (transpiled circuit, which synthesis method and seed produced it).
    """
    best, best_key, chosen = None, None, None
    for name, hls in SYNTHESIS.items():
        for seed in range(trials):
            pm = generate_preset_pass_manager(
                optimization_level=3,
                backend=backend,
                hls_config=hls,
                seed_transpiler=seed,
            )
            isa = pm.run(ansatz)
            key = (isa.num_nonlocal_gates(), isa.depth())
            if best is None or key < best_key:
                best, best_key, chosen = isa, key, f"{name} synthesis, seed {seed}"
    return best, chosen


def add_measurements(isa, n_qubits: int):
    """Copy of a transpiled circuit that measures its original qubits.

    Measuring the transpiled circuit, instead of transpiling again, keeps the
    same physical qubits and gates that the energies were measured on.

    The copy's global phase is set to 0. Transpiling leaves it as a long,
    unsimplified formula of the angles, with a term for almost every gate
    it rewrote. That formula is sent with every job: writing it for n = 5
    overflowed Python's stack, and IBM's server failed to parse it (error
    3211, circuit deserialization error). A global phase multiplies the
    whole state by one number, so it never changes measurement results.

    Args:
        isa: Transpiled circuit without measurements.
        n_qubits: Number of qubits before transpiling.

    Returns:
        The circuit, with bit i of register "meas" holding original qubit i.
    """
    if isa.layout is None:
        physical = list(range(n_qubits))
    else:
        physical = isa.layout.final_index_layout(filter_ancillas=True)
    measured = isa.copy()
    measured.global_phase = 0
    meas = ClassicalRegister(n_qubits, "meas")
    measured.add_register(meas)
    measured.barrier()
    measured.measure(physical, meas)
    return measured


def starting_angles(rng: np.random.Generator, reps: int) -> np.ndarray:
    """Random starting angles for one restart.

    QAOAAnsatz orders its angles beta_0..beta_(p-1), then gamma_0..gamma_(p-1).
    A moderate beta (0 to pi/2) and a small gamma (0 to 0.5) is a common
    starting point.
    """
    betas = rng.uniform(0, np.pi / 2, reps)
    gammas = rng.uniform(0, 0.5, reps)
    return np.concatenate([betas, gammas])


def run(
    flows,
    dist,
    backend_name=None,
    reps=2,
    starts=3,
    shots=4096,
    maxiter=150,
    seed=1,
    ping=60,
    encoding="binary",
    optimizer="cobyla",
    transpile_trials=5,
    truncate_fraction=0.0,
    cvar_alpha=1.0,
) -> dict:
    """Optimize the QAOA circuit, sample it, and return the results.

    Args:
        flows: Flow Matrix.
        dist: Distance matrix, dist[a, b] = distance between locations a and b.
        backend_name: IBM backend name, or None for the Aer simulator.
        reps: Number of QAOA layers p.
        starts: Random restarts of the optimizer.
        shots: Shots per optimizer step and for the final sampling.
        maxiter: Maximum optimizer iterations per restart.
        seed: Seed for the random starting angles.
        ping: Seconds between job status lines on hardware.
        encoding: "binary" or "onehot", see encoding.py.
        optimizer: "cobyla" or "spsa".
        transpile_trials: Transpiler seeds tried per synthesis method.
        truncate_fraction: Leave H_C terms smaller than this fraction of the
            largest out of the circuit (see ``ops.truncate``). Energies are
            still exact, so the optimizer minimizes the real cost.
        cvar_alpha: Minimize the average of the cheapest cvar_alpha of the
            shots (CVaR). 1 minimizes the plain average <H>.

    Returns:
        The problem, the settings, the energy, angles and sample record of
        every step of every restart, the best angles, and the final counts,
        as ``analysis.analyze`` expects.
    """
    problem = make_encoding(encoding, dist, flows)
    hamiltonian = problem.hamiltonian()
    # The circuit may use a truncated H_C, but energies always use the exact one.
    circuit_h = truncate(hamiltonian, truncate_fraction)
    ansatz = build_ansatz(circuit_h, reps)
    backend, sampler, session = get_primitives(backend_name)
    # Only hardware jobs have a queue to report on.
    wait = partial(
        wait_for_result,
        backend=backend if session is not None else None,
        ping=ping,
    )

    # Transpile once: pick physical qubits and rewrite the gates into the
    # backend's native set. The angles stay symbolic, so this one circuit
    # serves every step of the loop and the final sampling.
    isa, transpiled_with = transpile_best(ansatz, backend, transpile_trials)
    circuit = add_measurements(isa, ansatz.num_qubits)
    print(
        f"{problem.name} encoding: {problem.n_qubits} qubits, "
        f"{len(hamiltonian)} Pauli terms in H_C"
    )
    if len(circuit_h) < len(hamiltonian):
        message = f"circuit uses the {len(circuit_h)} terms >= {truncate_fraction:g} of the largest"
        if problem.n_qubits <= 20:  # small enough to check every bitstring
            rank = optimum_rank(problem, circuit_h)
            message += (
                ", the optimum is still its cheapest assignment" if rank == 1
                else f"; WARNING: the optimum ranks #{rank} under it"
            )
        print(message)
    print(
        f"{isa.num_qubits} qubits, depth {isa.depth()}, "
        f"{isa.num_nonlocal_gates()} two-qubit gates on {backend.name} "
        f"({transpiled_with})"
    )

    rng = np.random.default_rng(seed)
    # A separate generator, so the starting angles match COBYLA runs.
    spsa_rng = np.random.default_rng([seed, 1])
    objective = "<H>" if cvar_alpha == 1 else f"CVaR({cvar_alpha:g})"
    t0 = time.perf_counter()
    best, history, theta_history, best_samples = None, [], [], []
    try:
        for s in range(starts):
            x0 = starting_angles(rng, reps)
            result, hist, thetas, samples = run_qaoa(
                sampler, circuit, problem, x0, shots, maxiter, f"start {s}", wait,
                optimizer, spsa_rng, cvar_alpha,
            )
            valid_steps = sum(r["valid_fraction"] > 0 for r in samples)
            print(
                f"  start {s}: best {objective} = {min(hist):+.3f} "
                f"({len(hist)} evaluations, valid samples at {valid_steps})"
            )
            history.append(hist)
            theta_history.append(thetas)
            best_samples.append(samples)
            if best is None or result.fun < best.fun:  # keep the lowest-energy restart
                best = result
        # Sample the same circuit once more at the best angles.
        job = sampler.run([(circuit, best.x)], shots=shots)
        counts = wait(job, "final sampling")[0].data.meas.get_counts()
    finally:
        # Close the session even if a job failed, so it stops holding the
        # device for us.
        if session is not None:
            session.close()

    # Every optimizer step ran the circuit once, plus the final sampling.
    circuits_run = sum(len(h) for h in history) + 1
    data = {
        "flows": np.asarray(flows).tolist(),
        "dists": np.asarray(dist).tolist(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": backend.name,
        # Settings of this run.
        "encoding": problem.name,
        "penalty": problem.penalty,
        "reps": reps,
        "shots": shots,
        "optimizer": optimizer,
        # history holds the average of the cheapest cvar_alpha of each
        # step's shots; 1 means the plain average <H>.
        "cvar_alpha": cvar_alpha,
        "starts": starts,
        "maxiter": maxiter,
        "seed": seed,
        "transpile_trials": transpile_trials,
        "truncate": truncate_fraction,
        # The circuit that ran.
        "qubits": problem.n_qubits,
        "hamiltonian_terms": len(hamiltonian),
        "circuit_terms": len(circuit_h),  # fewer than above if truncated
        "transpiled_with": transpiled_with,
        "two_qubit_gates": isa.num_nonlocal_gates(),
        "depth": isa.depth(),
        "gate_counts": dict(isa.count_ops()),  # every gate type, e.g. cz, rz, sx
        # What it cost.
        "circuits_run": circuits_run,
        "total_shots": circuits_run * shots,
        "seconds": time.perf_counter() - t0,
        # Results.
        "theta": best.x.tolist(),
        "energy_source": "sampler",  # older files measured energy with the Estimator
        "history": history,
        "theta_history": theta_history,
        "best_samples": best_samples,
        "counts": counts,
    }
    return data
