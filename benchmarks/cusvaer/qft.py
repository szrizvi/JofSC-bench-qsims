import nvtx
import cusvaer
from qiskit import QuantumCircuit, transpile, ClassicalRegister, QuantumRegister
from cusvaer.backends import StatevectorSimulator
from math import pi
import pandas as pd
import os
import time
import sys
# import cupy as cp
# from cuquantum import contract, contract_path, CircuitToEinsum
# from cuquantum import cutensornet as cutn
with nvtx.annotate("PROFILER_START_CHECK", color="red"):
    print("[DEBUG] Sending NVTX start signal...")
    time.sleep(0.1)
options = {
  'cusvaer_comm_plugin_type': cusvaer.CommPluginType.MPI_MPICH,  # use MPICH MPI
  'cusvaer_comm_plugin_soname': 'libmpi.so',  # name of the MPI shared library
  'precision': 'single',
  'cusvaer_measure_time': True
}

simulator = StatevectorSimulator()
simulator.set_options(**options)

def make_circuit(nqubits):
    cr = ClassicalRegister(nqubits)
    qr = QuantumRegister(nqubits)
    circuit = QuantumCircuit(qr, cr)
    num_gates = 0
    for q in range(nqubits):
        circuit.h(q)
        num_gates += 1
        for p in range(q+1, nqubits):
            circuit.cp(pi*(1/(2**(p - q))), q, p)
            num_gates += 1
    for q in range(nqubits//2):
        circuit.swap(q, nqubits - q - 1)
        num_gates += 1
    circuit.measure_all()
    return circuit, num_gates

def run_circuit(circuit):
    start_time = time.time()
    circuit = transpile(circuit, simulator)
    with nvtx.annotate("cuSvaer_Full_Simulation", color="green"):
        job = simulator.run(circuit)
    execution_time = time.time() - start_time
    # print(f"Execution time: {execution_time} seconds")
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
    df.to_csv(sys.stdout, mode = 'a', header=True)

def run_benchmarks():
    benchmark = 'results/qft_8node_timebreakdown_2'
    nqubits_list = [30, 31, 32, 33, 34, 35, 36, 37, 38]
    i = int(os.getenv("NQUBITS"))
        # print("Running benchmark for", i, "qubits")
    circuit, num_gates = make_circuit(i)
    result = run_circuit(circuit)
    time_taken = result['time_taken']
    result_times_list = result['results'][0]['exectime']
    simulation_time_breakdown = result['results'][0]['simulation_breakdowns']
    # print(f"Completed {i}-qubit circuit, time taken: {time_taken} seconds, number of gates: {num_gates}")
    save_data(result_times_list, simulation_time_breakdown, time_taken, i, num_gates, benchmark)

run_benchmarks()