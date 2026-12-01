import json
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZGate, YGate, XGate, HGate, CXGate
from qiskit.circuit.library import QAOAAnsatz
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import SamplerV2 as RuntimeSampler
from qiskit_ibm_runtime import Batch, Session

from qiskit_ibm_runtime import EstimatorV2 as RuntimeEstimator
from scipy.optimize import minimize
from qiskit.visualization import plot_histogram
from qiskit.quantum_info import Statevector
import matplotlib.pyplot as plt
from qiskit.quantum_info import Operator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00-Setup-Start-Here"))
from _job_state import (
    DEFAULT_POLL_INTERVAL,
    extract_counts,
    save_last_job,
    wait_for_job,
)


def pruneInvalid(results:dict):
    pruned = {}

    for bitstring, num_shots in results.items():
        number_of_ones = bitstring.count('1')

        if number_of_ones == 1 and bitstring[1] != 1 and bitstring [3] != 1: #ball is in only 1 place, and not under the 2nd layer of pegs
            pruned[bitstring] = num_shots

    return pruned
        
def makeBinaryDecisionHamiltonian():
    I = SparsePauliOp("I")
    Z = SparsePauliOp("Z")

    n = 0.5 * (I - Z)  #|1><1| 

    
    n_A = I ^ n                # n on qubit 0 (A)
    n_B = n ^ I                # n on qubit 1 (B)

    alpha_A, alpha_B, beta_AB = 0.25, 1.3, 1.0

    H = alpha_A * n_A + alpha_B * n_B + beta_AB * (n_A @ n_B)
    print(H)
    return H
def convertBinaryDecisionHamiltonianToPauli():

    II = SparsePauliOp("II")
    IZ = SparsePauliOp("IZ")
    ZI = SparsePauliOp("ZI")
    ZZ = SparsePauliOp("ZZ")

    alpha_A, alpha_B, beta_AB = 0.25, 1.3, 1.0

    H = alpha_A * .5*(II-IZ)+alpha_B*.5*(II-ZI)+(beta_AB * ((.5*(II-IZ)) @ (.5*(II-ZI))))
    print(H)
    return H
from qiskit.quantum_info import SparsePauliOp



def makeUnbiasedTriangleHamiltonian():
    I = SparsePauliOp("I")
    Z = SparsePauliOp("Z")

    n = 0.5 * (I - Z)  # |1><1|

    n_A = I ^ I ^ n            # n on qubit 0 (A)
    n_B = I ^ n ^ I            # n on qubit 1 (B)
    n_C = n ^ I ^ I            # n on qubit 2 (C)

    alpha_A, alpha_B, alpha_C = 1.7, 0.3, -0.1
    beta_AB, beta_AC, beta_BC = 1.0, 1.0, 1.0

    H = (alpha_A * n_A + alpha_B * n_B + alpha_C * n_C
         + beta_AB * (n_A @ n_B) + beta_AC * (n_A @ n_C) + beta_BC * (n_B @ n_C))
        
    print(H)
    return H

def convertUnbiasedTriangleHamiltonianToPauli():

    III = SparsePauliOp("III")
    IIZ = SparsePauliOp("IIZ")
    IZI = SparsePauliOp("IZI")
    ZII = SparsePauliOp("ZII")

    alpha_A, alpha_B, alpha_C = 1.7, 0.3, -0.1
    beta_AB, beta_AC, beta_BC = 1.0, 1.0, 1.0

    H = (alpha_A * .5*(III-IIZ) + alpha_B * .5*(III-IZI) + alpha_C * .5*(III-ZII)
         + (beta_AB * ((.5*(III-IIZ)) @ (.5*(III-IZI))))
         + (beta_AC * ((.5*(III-IIZ)) @ (.5*(III-ZII))))
         + (beta_BC * ((.5*(III-IZI)) @ (.5*(III-ZII))))
    )
    print(H)
    return H



# ======================== BIASED TRIANGLE ========================

def makeBiasedTriangleHamiltonian():
    I = SparsePauliOp("I")
    Z = SparsePauliOp("Z")

    n = 0.5 * (I - Z)  # |1><1|

    n_A = I ^ I ^ n            # n on qubit 0 (A)
    n_B = I ^ n ^ I            # n on qubit 1 (B)
    n_C = n ^ I ^ I            # n on qubit 2 (C)

    alpha_A, alpha_B, alpha_C = 1.7, 0.3, -0.1
    beta_AB, beta_AC, beta_BC = -0.25, -0.5, 1.4
    

    H = (alpha_A * n_A + alpha_B * n_B + alpha_C * n_C
         + beta_AB * (n_A @ n_B) + beta_AC * (n_A @ n_C) + beta_BC * (n_B @ n_C)
         )
    print(H)
    return H

def convertBiasedTriangleHamiltonianToPauli():

    III = SparsePauliOp("III")
    IIZ = SparsePauliOp("IIZ")
    IZI = SparsePauliOp("IZI")
    ZII = SparsePauliOp("ZII")

    alpha_A, alpha_B, alpha_C = 1.7, 0.3, -0.1
    beta_AB, beta_AC, beta_BC = -0.25, -0.5, 1.4

    H = (alpha_A * .5*(III-IIZ) + alpha_B * .5*(III-IZI) + alpha_C * .5*(III-ZII)
         + (beta_AB * ((.5*(III-IIZ)) @ (.5*(III-IZI))))
         + (beta_AC * ((.5*(III-IIZ)) @ (.5*(III-ZII))))
         + (beta_BC * ((.5*(III-IZI)) @ (.5*(III-ZII))))
         )
    print(H)
    return H


# ======================== LINEAR EXCHANGE ========================

def makeLinearExchangeHamiltonian():
    I = SparsePauliOp("I")
    X = SparsePauliOp("X")
    Y = SparsePauliOp("Y")
    Z = SparsePauliOp("Z")

    n = 0.5 * (I - Z)          # |1><1|
    up = 0.5 * (X - 1j * Y)    # a†  = |1><0|
    down = 0.5 * (X + 1j * Y)  # a   = |0><1|

    n_A = I ^ I ^ n            # n on qubit 0 (A)
    n_B = I ^ n ^ I            # n on qubit 1 (B)
    n_C = n ^ I ^ I            # n on qubit 2 (C)

    a_dag, a = I ^ I ^ up, I ^ I ^ down    # qubit 0 (A)
    b_dag, b = I ^ up ^ I, I ^ down ^ I    # qubit 1 (B)
    c_dag, c = up ^ I ^ I, down ^ I ^ I    # qubit 2 (C)

    alpha_A, alpha_B, alpha_C = 0.7, 0.5, 0.6
    beta_AB, beta_BC = -0.25, 1.4
    t = 1.0

    H = (alpha_A * n_A + alpha_B * n_B + alpha_C * n_C
         + beta_AB * (n_A @ n_B) + beta_BC * (n_B @ n_C)
         + t * (a_dag @ b + b_dag @ a)
         + t * (b_dag @ c + c_dag @ b))
    print(H)
    return H

def convertLinearExchangeHamiltonianToPauli():

    III = SparsePauliOp("III")
    IIZ = SparsePauliOp("IIZ")
    IZI = SparsePauliOp("IZI")
    ZII = SparsePauliOp("ZII")
    IIX = SparsePauliOp("IIX")
    IXI = SparsePauliOp("IXI")
    XII = SparsePauliOp("XII")
    IIY = SparsePauliOp("IIY")
    IYI = SparsePauliOp("IYI")
    YII = SparsePauliOp("YII")

    alpha_A, alpha_B, alpha_C = 0.7, 0.5, 0.6
    beta_AB, beta_BC = -0.25, 1.4
    t = 1.0

    H = (alpha_A * .5*(III-IIZ) + alpha_B * .5*(III-IZI) + alpha_C * .5*(III-ZII)
         + (beta_AB * ((.5*(III-IIZ)) @ (.5*(III-IZI))))
         + (beta_BC * ((.5*(III-IZI)) @ (.5*(III-ZII))))
         + t * .5*((IIX @ IXI) + (IIY @ IYI))
         + t * .5*((IXI @ XII) + (IYI @ YII)))
    print(H)
    return H

def convertHamiltonianToQiskitCircut(H):
    H=H.simplify()
    qc = QAOAAnsatz(H,1)
    print(qc.decompose(reps=2).draw())
DEFAULT_BACKEND = "ibm_rensselaer"

#copyed from provided files
def run_on_hardware(
    circuit: QuantumCircuit,
    shots: int,
    backend_name: str,
    account_name: str,
    preferred_instance: str = "MANE-4960-dedicated",
    poll_interval: int = DEFAULT_POLL_INTERVAL,
) -> dict | None:
    """Run a quantum circuit on IBM hardware via Qiskit Runtime.

    Transpiles the circuit for the target backend, submits the job, and waits
    for results. The job ID is saved to disk for recovery if interrupted.

    Parameters
    ----------
    circuit : QuantumCircuit
        The quantum circuit to run.
    shots : int
        Number of shots (repetitions) for sampling.
    backend_name : str
        Name of the IBM backend (e.g., "ibm_rensselaer").
    account_name : str
        Name of the saved IBM Quantum account.
    preferred_instance : str, optional
        Instance name to warn about if not active (default: PREFERRED_INSTANCE).
    poll_interval : int, optional
        Seconds between status checks (default: DEFAULT_POLL_INTERVAL).

    Returns
    -------
    dict or None
        Dictionary mapping bitstrings to counts if successful, None if the
        connection failed or the job was interrupted.
    """
    print(
        f"\n--- Running on IBM hardware backend '{backend_name}', "
        f"{shots} shots ---"
    )
    start_time = time.perf_counter()

    try:
        service = QiskitRuntimeService(name=account_name)
        backend = service.backend(backend_name)
    except Exception as exc:  # noqa: BLE001 - report connection failure
        print(f"Could not reach backend '{backend_name}': {exc}")
        print(
            "Check that 02_save_token.py has been run, and run "
            "03_check_token.py to see which instances (and backends) you "
            "actually have access to. If the class backend has a different "
            f"name, pass it with: --backend <name>"
        )
        return None

    print(f"Connected to {backend.name} ({backend.num_qubits} qubits)")

    # Warn (don't block) if not on the preferred priority-queue instance.
    # Using a different instance just means longer wait times.
    # active_account()["instance"] is a CRN, not a friendly name, so look up
    # the matching name from the account's list of available instances.
    active_crn = service.active_account()["instance"]
    active_instance = next(
        (inst["name"] for inst in service.instances() if inst["crn"] == active_crn),
        active_crn,
    )
    if active_instance != preferred_instance:
        print(
            f"** Note **  You're using instance '{active_instance}', not the "
            f"preferred instance '{preferred_instance}'. Your job may "
            "wait longer in the queue than necessary.\n"
            "To switch instances:\n"
            "  1. Run: uv run 02_save_token.py\n"
            f"  2. When prompted, select '{preferred_instance}'\n"
            "  3. Re-run this script"
        )

    # Extra step, only needed for real hardware: convert to an ISA
    # (Instruction Set Architecture) circuit that is transpiled into this
    # backend's actual basis gates and qubit connectivity. The simulator
    # above skipped this because it supports every gate directly and has
    # no connectivity restrictions.
    transpile_start = time.perf_counter()
    pass_manager = generate_preset_pass_manager(
        backend=backend, optimization_level=1
    )
    isa_circuit = pass_manager.run(circuit)
    transpile_time = time.perf_counter() - transpile_start
    print(f"Transpiled circuit in {transpile_time:.2f}s")

    # Steps 4-5 again, this time targeting real hardware: same PUB shape,
    # but the sampler now runs in "backend mode" against the IBM backend.
    pub = (isa_circuit,)
    sampler = RuntimeSampler(mode=backend)

    # Step 6: submit, then retrieve. Save the job ID to disk *before*
    # waiting. The queue can be long, and the job keeps running on IBM's
    # servers even if this script's connection drops while it waits.
    job = sampler.run([pub], shots=shots)
    save_last_job(job.job_id(), backend.name, account_name)
    print(f"Submitted job {job.job_id()} on {backend.name}.")
    print(
        "If this script is interrupted, retrieve the result later with:\n"
        "  uv run 05_retrieve_job.py"
    )
    print(f"Waiting for job results (checking every {poll_interval}s)...")

    try:
        result = wait_for_job(job, backend, poll_interval=poll_interval)
    except (KeyboardInterrupt, Exception) as exc:
        if isinstance(exc, KeyboardInterrupt):
            cause = "Cancelled."
        else:
            cause = f"Lost connection: {exc}"
        print(
            f"\n{cause} The job (id: {job.job_id()}) is still running on IBM's "
            "servers -- it doesn't need this script to stay connected.\n"
            "To pick it back up:\n"
            "  1. Reconnect (if needed), then open a terminal here.\n"
            "  2. Run:\n"
            "       uv run 05_retrieve_job.py\n"
            f"     (or:  uv run 05_retrieve_job.py {job.job_id()})\n"
            "  3. It will reconnect, show the job's status, and wait "
            "for it to finish if needed."
        )
        return None

    # Step 7: post-process, exactly as with the Aer result above.
    pub_result = result[0]
    _, counts = extract_counts(pub_result)

    elapsed = time.perf_counter() - start_time
    print(f"\n*** Hardware job completed! ***")
    print(f"Counts: {counts}")
    print(f"Total elapsed time: {elapsed:.2f}s")
    return counts

def main() -> int:
    
    #problem 1
    qc = QuantumCircuit(7,5)

    qc.x(4)
    qc.h(0)

    qc.cx(0,4); qc.cx(0,3)          
    qc.x(0)
    qc.cx(0,4); qc.cx(0,5)          
    qc.x(0)

    qc.h(1)
    qc.cswap(1,3,2)               
    qc.cswap(1,5,4)                
    qc.x(1)
    qc.cswap(1,3,4)              
    qc.cswap(1,5,6)              
    qc.x(1)

    qc.measure([2,3,4,5,6], [0,1,2,3,4])
    
    print(qc.draw())

    #sampler (comment out sampler code if running on hardware)
    #resultSampler = StatevectorSampler().run([qc], shots=10000).result()
    #countsSampler = resultSampler[0].data.c.get_counts()  
    #plot_histogram(countsSampler)
    #plt.show()

    countsHardware = run_on_hardware(qc,10000, DEFAULT_BACKEND,"default")
    plot_histogram(countsHardware)
    plt.show()
    
    pruntedCounts = pruneInvalid(countsHardware)
    plot_histogram(pruntedCounts)
    plt.show()
    
    #problem2
    #binary decision
    makeBinaryDecisionHamiltonian()
    H = convertBinaryDecisionHamiltonianToPauli()
    convertHamiltonianToQiskitCircut(H)
    #unbiased triangle
    makeUnbiasedTriangleHamiltonian()
    H = convertUnbiasedTriangleHamiltonianToPauli()
    convertHamiltonianToQiskitCircut(H)
    #biased trianlge
    makeBiasedTriangleHamiltonian()
    H= convertBiasedTriangleHamiltonianToPauli()
    convertHamiltonianToQiskitCircut(H)
    #linear exchange
    makeLinearExchangeHamiltonian()
    H = convertLinearExchangeHamiltonianToPauli()
    convertHamiltonianToQiskitCircut(H)
    return 0
    
if __name__ == "__main__":
    main()

