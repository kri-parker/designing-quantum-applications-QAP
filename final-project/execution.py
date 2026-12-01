"""Execution: build the QAOA loop and run the QAP.

The variational loop:

    1. A classical optimizer (COBYLA) proposes the QAOA angles (beta, gamma).
    2. The Estimator runs the circuit and returns the average energy <H>.
    3. The optimizer lowers <H> and goes back to step 1.

Because the landscape has many local minima, the loop is restarted from a
few random points. The best angles found are then used to sample the circuit,
and the counts go to analysis.py.

Called from main.py. With no backend name it runs on the Aer simulator;
with one it runs on IBM hardware inside a single Session.
"""

import time

import numpy as np
from encoding import bits_from_key, build_ansatz, decode_ans
from ops import build_hamiltonian, scaled_qubo
from qiskit import ClassicalRegister
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from scipy.optimize import minimize


def get_primitives(backend_name: str | None):
    """Create the backend, the Estimator, the Sampler and, on hardware, a Session.

    Args:
        backend_name: IBM backend name, or None for the Aer simulator.

    Returns:
        (backend, estimator, sampler, session). The session is None on the
        simulator.
    """
    if backend_name is None:
        return AerSimulator(), AerEstimator(), AerSampler(), None
    # Only hardware runs need qiskit_ibm_runtime and a saved IBM account.
    from qiskit_ibm_runtime import (
        EstimatorV2,
        QiskitRuntimeService,
        SamplerV2,
        Session,
    )

    backend = QiskitRuntimeService().backend(backend_name)
    # A Session keeps our place at the front of the queue for the whole loop.
    # Without it, every step (which needs the previous result) would wait in
    # line again.
    session = Session(backend=backend)
    return backend, EstimatorV2(mode=session), SamplerV2(mode=session), session


def run_qaoa(estimator, circuit, hamiltonian, x0, shots: int, maxiter: int):
    """Minimize <H>(theta) with COBYLA.

    Args:
        estimator: Estimator primitive that returns <H>.
        circuit: Transpiled QAOA circuit.
        hamiltonian: Cost Hamiltonian on the same qubit layout as ``circuit``.
        x0: Starting angles (beta, gamma) in radians.
        shots: Shots per energy estimate.
        maxiter: Maximum optimizer iterations.

    Returns:
        (optimizer result, list of every energy evaluated, list of the
        angles each energy was evaluated at).
    """
    history, thetas = [], []
    # The Estimator takes a target standard error rather than a shot count.
    # For an observable with values near +-1, N shots give about 1 / sqrt(N).
    precision = 1 / np.sqrt(shots)

    def cost(theta):
        """Energy at the angles ``theta``, recorded in ``history``."""
        job = estimator.run([(circuit, hamiltonian, theta, precision)])
        history.append(float(job.result()[0].data.evs))
        thetas.append([float(t) for t in theta])
        return history[-1]

    result = minimize(cost, x0, method="COBYLA", options={"maxiter": maxiter})
    return result, history, thetas


def add_measurements(isa, n_qubits: int):
    """Copy of a transpiled circuit that measures its original qubits.

    Measuring the transpiled circuit, instead of transpiling again, keeps the
    same physical qubits and gates that the energies were measured on.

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
    meas = ClassicalRegister(n_qubits, "meas")
    measured.add_register(meas)
    measured.barrier()
    measured.measure(physical, meas)
    return measured


def best_sample(counts: dict, Q: np.ndarray, offset: float) -> dict:
    """Lowest-energy bitstring in one set of counts, valid or not.

    Args:
        counts: Counts from the Sampler.
        Q: Scaled QUBO matrix, see ``ops.scaled_qubo``.
        offset: Constant term of the QUBO.

    Returns:
        Its bits in qubit order, its energy, and whether it is valid.
    """
    samples = [bits_from_key(key) for key in counts]
    x = np.array([[int(b) for b in bits] for bits in samples], dtype=float)
    energies = np.sum((x @ Q) * x, axis=1) + offset
    k = int(np.argmin(energies))
    n = round(len(Q) ** 0.5)
    return {
        "bits": samples[k],
        "energy": float(energies[k]),
        "valid": decode_ans(samples[k], n) is not None,
    }


def sample_steps(sampler, circuit, thetas, Q, offset, shots: int) -> list[dict]:
    """Best sample at every optimizer step of one restart, using one job.

    Args:
        sampler: Sampler primitive.
        circuit: Transpiled QAOA circuit with measurements, angles symbolic.
        thetas: Angles at each step.
        Q: Scaled QUBO matrix.
        offset: Constant term of the QUBO.
        shots: Shots per step.

    Returns:
        One ``best_sample`` record per step.
    """
    job = sampler.run([(circuit, np.array(thetas))], shots=shots)
    meas = job.result()[0].data.meas
    return [
        best_sample(meas.get_counts(k), Q, offset) for k in range(len(thetas))
    ]


def run(
    flows,
    dist,
    backend_name=None,
    reps=2,
    starts=3,
    shots=4096,
    maxiter=150,
    seed=1,
    track_samples=False,
) -> dict:
    """Optimize the QAOA circuit, sample it, and return the results.

    Args:
        flows: Flow Matrix.
        dist: Distance matrix, dist[a, b] = cost of going from city a to city b.
        backend_name: IBM backend name, or None for the Aer simulator.
        reps: Number of QAOA layers p.
        starts: Random restarts of the optimizer.
        shots: Shots per energy estimate and for the final sampling.
        maxiter: Maximum optimizer iterations per restart.
        seed: Seed for the random starting angles.
        track_samples: Also sample the circuit at every optimizer step and
            keep the best bitstring of each. This takes one extra job per
            restart, with ``shots`` shots for every step.

    Returns:
        The problem, the settings, the energy and angle history of every
        restart, the best angles, and the sampled counts, as
        ``analysis.analyze`` expects. With ``track_samples``, also the best
        sample at every step, unless that extra sampling failed.
    """
    hamiltonian = build_hamiltonian(dist,flows)
    ansatz = build_ansatz(hamiltonian, reps)
    backend, estimator, sampler, session = get_primitives(backend_name)

    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    # Transpile once: pick physical qubits and rewrite the gates into the
    # backend's native set. The angles stay symbolic, so this serves every
    # step of the loop. The Hamiltonian must follow the same qubit layout.
    isa = pm.run(ansatz)
    isa_h = hamiltonian.apply_layout(isa.layout)
    print(
        f"{isa.num_qubits} qubits, depth {isa.depth()}, "
        f"{isa.num_nonlocal_gates()} two-qubit gates on {backend.name}"
    )

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best, history, theta_history, best_samples = None, [], [], []
    try:
        for s in range(starts):
            # QAOAAnsatz orders its parameters beta_0..beta_(p-1), then
            # gamma_0..gamma_(p-1). Small gamma and moderate beta is a
            # common starting point.
            x0 = np.concatenate(
                [rng.uniform(0, np.pi / 2, reps), rng.uniform(0, 0.5, reps)]
            )
            result, hist, thetas = run_qaoa(
                estimator, isa, isa_h, x0, shots, maxiter
            )
            print(
                f"  start {s}: best <H> = {min(hist):+.3f} "
                f"({len(hist)} evaluations)"
            )
            history.append(hist)
            theta_history.append(thetas)
            if best is None or result.fun < best.fun:
                best = result
        # Fix the best angles, add measurements, and sample the circuit.
        measured = ansatz.assign_parameters(best.x)
        measured.measure_all()
        counts = (
            sampler.run([pm.run(measured)], shots=shots)
            .result()[0]
            .data.meas.get_counts()
        )
        if track_samples:
            # The main results are already in hand, so a failure here must
            # not throw them away.
            try:
                Q, offset = scaled_qubo(dist, flows)
                circuit = add_measurements(isa, ansatz.num_qubits)
                for s, thetas in enumerate(theta_history):
                    print(f"  sampling the {len(thetas)} steps of start {s}")
                    best_samples.append(
                        sample_steps(sampler, circuit, thetas, Q, offset, shots)
                    )
            except Exception as exc:
                best_samples = []
                print(f"  could not sample the steps, skipping: {exc!r}")
    finally:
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
        "history": history,
        "theta_history": theta_history,
        "counts": counts,
    }
    if best_samples:
        data["best_samples"] = best_samples
    return data
