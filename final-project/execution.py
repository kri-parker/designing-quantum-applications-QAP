"""Execution: run QAOA on the QAP and collect the results.

The variational loop:

    1. A classical optimizer (COBYLA) proposes the QAOA angles (beta, gamma).
    2. The Sampler measures the circuit, and the average energy <H> is
       computed from those bitstrings with the encoding's energy function
       (the QUBO for one-hot, the HOBO for binary, see ops.py).
    3. The optimizer lowers <H> and goes back to step 1.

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
from ops import make_encoding
from qiskit import ClassicalRegister
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from scipy.optimize import minimize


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


def summarize_counts(counts: dict, problem):
    """Average energy and best sample of one set of counts.

    Args:
        counts: Counts from the Sampler, with qubit 0 rightmost in each key.
        problem: The encoded QAP, from ``ops.make_encoding``. Its energies
            equal H_C's, so the average is the <H> an Estimator would return.

    Returns:
        (average energy, record). The record has the lowest-energy sample's
        bits in qubit order, its energy and whether it is valid, plus the
        fraction of all shots that were valid assignments.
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
    }
    return float(weights @ energies / weights.sum()), record


def run_qaoa(
    sampler,
    circuit,
    problem,
    x0,
    shots: int,
    maxiter: int,
    label: str = "QAOA",
    wait=wait_for_result,
):
    """Minimize <H>(theta) with COBYLA, measuring <H> with the Sampler.

    Args:
        sampler: Sampler primitive.
        circuit: Transpiled QAOA circuit with measurements, angles symbolic.
        problem: The encoded QAP, from ``ops.make_encoding``.
        x0: Starting angles (beta, gamma) in radians.
        shots: Shots per step.
        maxiter: Maximum optimizer iterations.
        label: Name of this restart, shown in the job status lines.
        wait: Called as ``wait(job, label)`` to get a job's result.

    Returns:
        (optimizer result, energy at each step, angles at each step, sample
        record at each step from ``summarize_counts``).
    """
    history, thetas, samples = [], [], []

    def cost(theta):
        """Energy at the angles ``theta``, recorded with its samples."""
        job = sampler.run([(circuit, theta)], shots=shots)
        result = wait(job, f"{label}, step {len(history) + 1}")
        energy, record = summarize_counts(result[0].data.meas.get_counts(), problem)
        history.append(energy)
        thetas.append([float(t) for t in theta])
        samples.append(record)
        return energy

    result = minimize(cost, x0, method="COBYLA", options={"maxiter": maxiter})
    return result, history, thetas, samples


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

    Returns:
        The problem, the settings, the energy, angles and sample record of
        every step of every restart, the best angles, and the final counts,
        as ``analysis.analyze`` expects.
    """
    problem = make_encoding(encoding, dist, flows)
    hamiltonian = problem.hamiltonian()
    ansatz = build_ansatz(hamiltonian, reps)
    backend, sampler, session = get_primitives(backend_name)
    # Only hardware jobs have a queue to report on.
    wait = partial(
        wait_for_result,
        backend=backend if session is not None else None,
        ping=ping,
    )

    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    # Transpile once: pick physical qubits and rewrite the gates into the
    # backend's native set. The angles stay symbolic, so this one circuit
    # serves every step of the loop and the final sampling.
    isa = pm.run(ansatz)
    circuit = add_measurements(isa, ansatz.num_qubits)
    print(
        f"{problem.name} encoding: {problem.n_qubits} qubits, "
        f"{len(hamiltonian)} Pauli terms in H_C"
    )
    print(
        f"{isa.num_qubits} qubits, depth {isa.depth()}, "
        f"{isa.num_nonlocal_gates()} two-qubit gates on {backend.name}"
    )

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best, history, theta_history, best_samples = None, [], [], []
    try:
        for s in range(starts):
            x0 = starting_angles(rng, reps)
            result, hist, thetas, samples = run_qaoa(
                sampler, circuit, problem, x0, shots, maxiter, f"start {s}", wait
            )
            valid_steps = sum(r["valid_fraction"] > 0 for r in samples)
            print(
                f"  start {s}: best <H> = {min(hist):+.3f} "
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

    data = {
        "flows": np.asarray(flows).tolist(),
        "dists": np.asarray(dist).tolist(),
        "backend": backend.name,
        "reps": reps,
        "shots": shots,
        "seconds": time.perf_counter() - t0,
        "theta": best.x.tolist(),
        "energy_source": "sampler",  # older files measured energy with the Estimator
        "encoding": problem.name,
        "penalty": problem.penalty,
        "history": history,
        "theta_history": theta_history,
        "best_samples": best_samples,
        "counts": counts,
    }
    return data
