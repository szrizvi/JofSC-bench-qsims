import cusvaer
from qiskit import QuantumCircuit, transpile, ClassicalRegister, QuantumRegister
from cusvaer.backends import StatevectorSimulator
import pandas as pd
import os
import time
import sys
import numpy as np

options = {
  'cusvaer_comm_plugin_type': cusvaer.CommPluginType.MPI_MPICH,  # use MPICH MPI
  'cusvaer_comm_plugin_soname': 'libmpi.so',  # name of the MPI shared library
  'precision': 'single'  # single precision
}

simulator = StatevectorSimulator()
simulator.set_options(**options)

def make_circuit(nqubits):
    secret = QuantumRegister(1, "Q")
    ebitsa = QuantumRegister((nqubits - 1) // 2, "A")
    ebitsb = QuantumRegister((nqubits - 1) // 2, "B")

    cr = ClassicalRegister(3, "c")
    qc = QuantumCircuit(secret, ebitsa, ebitsb, cr)
    num_gates = 0
    print(((nqubits - 1) // 2) - 1)
    Alice = ((nqubits - 1) // 2) - 1
    Bob = 0
    qc.h(ebitsa[Alice])
    qc.cx(ebitsa[Alice], ebitsb[Bob])

    for n in range(Alice):
        qc.swap(ebitsb[Bob], ebitsb[Bob + 1])
        qc.swap(ebitsa[Alice], ebitsa[Alice - 1])
        Alice = Alice - 1
        Bob = Bob + 1

    qc.barrier()

    np.random.seed(42)  # fixing seed for repeatability

    theta = 0.3
    varphi = np.random.uniform(0.0, 2.0) * np.pi  # from 0 to 2*pi
    
    qc.u(theta, varphi, 0.0, secret)
    
    # Entangle Alice's two qubits
    qc.cx(secret, ebitsa[Alice])
    qc.h(secret)
    
    qc.barrier()
    
    # Make measurements of Alice's qubits and store the results in the classical register.
    qc.measure(ebitsa[Alice], cr[1])
    qc.measure(secret, cr[0])
    
    # Send instructions to Bob's qubits based on the outcome of Alice's measurements.
    qc.x(ebitsb[Bob]).c_if(cr[1], 1)  # if cr[0] == 1, apply X gate
    qc.z(ebitsb[Bob]).c_if(cr[1], 1)  # if cr[1] == 1, apply Z gate

    
    qc.barrier()
    
    # Invert the preparation we did for Carl's qubit so we can check whether we did this correctly.
    qc.u(theta, varphi, 0.0, ebitsb[Bob]).inverse()  # inverse of u(theta,varphi,0.0)
    qc.measure(ebitsb[Bob], cr[2])  # add measurement gate

    return qc, num_gates

def run_circuit(circuit):
    start_time = time.time()
    circuit = transpile(circuit, simulator)
    job = simulator.run(circuit, shots=1024)
    execution_time = time.time() - start_time
    print(f"Execution time: {execution_time} seconds")
    result = job.result().to_dict()
    return result

def save_data(results, simulation_breakdowns, total_time, nqubits, num_gates, benchmark):
    records = []
    row = {"nqubits": nqubits, "num_gates": num_gates, "total_time_taken": total_time}
    for key, val in simulation_breakdowns.items():
        row[key] = val
    for group in results:
        for phase, duration in group:
            if phase.replace(" ", "_") not in row:
                row[phase.replace(" ", "_")] = duration
            else:
                row[phase.replace(" ", "_")] += duration
    records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(sys.stdout, header=True)

def run_benchmarks():
    benchmark = 'results/teleportation_circ_timebreakdown'
    times = []
    num_gates_list = []
    i = int(os.getenv("NQUBITS"))
    print("Running benchmark for", i, "qubits")
    circuit, num_gates = make_circuit(i)
    result = run_circuit(circuit)
    time_taken = result['time_taken']
    result_times_list = result['results'][0]['exectime']
    simulation_time_breakdown = result['results'][0]['simulation_breakdowns']
    print(f"Completed {i}-qubit circuit, time taken: {time_taken} seconds, number of gates: {num_gates}")
    save_data(result_times_list, simulation_time_breakdown, time_taken, i, num_gates, benchmark)

run_benchmarks()