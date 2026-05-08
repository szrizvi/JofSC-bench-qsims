import cusvaer
import numpy as np
import time
from qiskit import QuantumCircuit, transpile
from qiskit_aer.primitives import Estimator as AerEstimator
from qiskit.quantum_info import SparsePauliOp
from cusvaer.backends import StatevectorSimulator
import pandas as pd
import os
import sys
# -----------------------

# -----------------------
def vqe_ansatz(n_qubits, layers=2):
    qc = QuantumCircuit(n_qubits)
    for _ in range(layers):
        
        for q in range(n_qubits):
            theta = np.random.rand() * 2 * np.pi
            phi = np.random.rand() * 2 * np.pi
            qc.ry(theta, q)
            qc.rz(phi, q)
        
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
    qc.measure_all()
    return qc
# -----------------------
# -----------------------

# -----------------------
# -----------------------
options = {
    'cusvaer_comm_plugin_type': cusvaer.CommPluginType.MPI_MPICH,
    'cusvaer_comm_plugin_soname': 'libmpi.so',
    'precision': 'single',
}
# -----------------------
# -----------------------
simulator = StatevectorSimulator()
simulator.set_options(**options)

estimator = AerEstimator(run_options= {"method": "statevector", "shots": None}, approximation=True)
estimator.set_options(device='GPU', cuStateVec_enable=True)

def Hpauli(dict,N):
    tableop = ""
    tableind = []
    for index, Pauli in sorted(dict.items(),reverse=True):
        tableop+=Pauli
        tableind.append(index)
    operator = SparsePauliOp.from_sparse_list([(tableop, tableind, 1)], num_qubits = N)
    return operator.simplify()


def run_circuit(circuit):
    # size = 20
    # dicts = {}
    # for i in range(size):
    #     dicts[i]='Z'

    start_time = time.time()
    circuit = transpile(circuit, simulator)
    job = simulator.run(circuit)
    # result = estimator.run(circuit, Hpauli(dicts,size), shots=None, approximation=False).result()
    # print(result)
    execution_time = time.time() - start_time
    # print(f"Execution time: {execution_time} seconds")
    result = job.result().to_dict()
    # print(result)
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
    df.to_csv(sys.stdout, mode = 'a', header=True)

def run_benchmarks():
    benchmark = 'results/vqe_8node_timebreakdown'
    nqubits_list = [20]
    i = int(os.getenv("NQUBITS"))
    # print("Running benchmark for", i, "qubits")
    circuit = vqe_ansatz(i, layers=30)
    result = run_circuit(circuit)
    time_taken = result['time_taken']
    result_times_list = result['results'][0]['exectime']
    simulation_time_breakdown = result['results'][0]['simulation_breakdowns']
    print(f"Completed {i}-qubit circuit, time taken: {time_taken} seconds, number of gates: {circuit.size()}")
    save_data(result_times_list, simulation_time_breakdown, time_taken, i, circuit.size(), benchmark)

run_benchmarks()