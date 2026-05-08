import cusvaer
from qiskit import QuantumCircuit, transpile, ClassicalRegister, QuantumRegister
from cusvaer.backends import StatevectorSimulator
import pandas as pd
import os
import time
import sys

options = {
  'cusvaer_comm_plugin_type': cusvaer.CommPluginType.MPI_MPICH,  # use MPICH MPI
  'cusvaer_comm_plugin_soname': 'libmpi.so',  # name of the MPI shared library
  'precision': 'single'  # single precision
}

simulator = StatevectorSimulator()
simulator.set_options(**options)

def make_circuit(nqubits):
    cr = ClassicalRegister(nqubits)
    qr = QuantumRegister(nqubits)
    circuit = QuantumCircuit(qr, cr)
    num_gates = 0
    for n in range(1): # number of iterations
        for i in range(nqubits - 1):
            circuit.h(i)
            circuit.cx(i, (i+1))
            num_gates += 2
        circuit.measure(qr[nqubits - n - 1], cr[nqubits - n - 1])
        num_gates += 1
        circuit.x(qr[nqubits - n - 1]).c_if(cr[nqubits - n - 1], 1)
        if cr[nqubits - n - 1] == 1:
            num_gates += 1
        # circuit.x(qr[nqubits - n - 1])

    circuit.measure_all()
    return circuit

def run_circuit(circuit):
    start_time = time.time()
    circuit = transpile(circuit, simulator)
    job = simulator.run(circuit)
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
    benchmark = 'results/conditional_circ_4node_timebreakdown'
    times = []
    num_gates_list = []
    nqubits_list = [20, 22, 24, 26, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38]
    for i in nqubits_list:
        print("Running benchmark for", i, "qubits")
        circuit, num_gates = make_circuit(i)
        result = run_circuit(circuit)
        time_taken = result['time_taken']
        result_times_list = result['results'][0]['exectime']
        simulation_time_breakdown = result['results'][0]['simulation_breakdowns']
        print(f"Completed {i}-qubit circuit, time taken: {time_taken} seconds, number of gates: {num_gates}")
        save_data(result_times_list, simulation_time_breakdown, time_taken, i, num_gates, benchmark)

# run_benchmarks()
print(make_circuit(4))