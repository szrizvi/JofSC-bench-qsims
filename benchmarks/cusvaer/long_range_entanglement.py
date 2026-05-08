
import numpy as np
import qiskit
import os
import pandas as pd
import cusvaer
from qiskit import QuantumCircuit, transpile, ClassicalRegister, QuantumRegister
from cusvaer.backends import StatevectorSimulator
import sys
import math
import random
import time
import pdb

single_qubit_gates = ['h', 'x']

options = {
  'cusvaer_comm_plugin_type': cusvaer.CommPluginType.MPI_MPICH,  # use MPICH MPI
  'cusvaer_comm_plugin_soname': 'libmpi.so',  # name of the MPI shared library
  'precision': 'single'  # single precision
}

# # create StatevectorSimulator instead of using Aer.get_backend()
simulator = StatevectorSimulator()
simulator.set_options(**options)

def _add_random_single_qubit_gate(circuit, qbit):
    global single_qubit_gates
    gate_index = np.random.randint(0, len(single_qubit_gates))

    if gate_index == 0:
        circuit.h(qbit)
    else: 
        circuit.x(qbit)

def make_circuit(nqubits):
    cr = qiskit.ClassicalRegister(nqubits)
    qr = qiskit.QuantumRegister(nqubits)
    circuit = qiskit.QuantumCircuit(qr, cr)
    num_gates = 0
    long_range_min = nqubits // 2   # require at least this separation

    for ctrl in range(nqubits):
        for target in range(nqubits):  # about nqubits targets per ctrl
            # pick a target far from ctrl
            target = (ctrl + long_range_min) % nqubits
            
            if ctrl == target:
                continue
            
            for qbit in [ctrl, target]:
                _add_random_single_qubit_gate(circuit, qbit)
                num_gates += 1

            circuit.cx(ctrl, target)
            num_gates += 1

            for qbit in [ctrl, target]:
                _add_random_single_qubit_gate(circuit, qbit)
                num_gates += 1
    circuit.measure_all()

    return circuit, num_gates


def run_circuit(circuit):
    start_time = time.time()
    # pdb.set_trace()
    job = simulator.run(circuit)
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
    df.to_csv(sys.stdout, header=True)

def run_benchmarks():
    benchmark = 'results/LR_entanglement_4node_timebreakdown'
    times = []
    num_gates_list = []
    nqubits_list = [34]
    i = int(os.getenv("NQUBITS"))
    circuit, num_gates = make_circuit(i)
    result = run_circuit(circuit)
    time_taken = result['time_taken']
    result_times_list = result['results'][0]['exectime']
    simulation_time_breakdown = result['results'][0]['simulation_breakdowns']
    print(f"nqubits: {i}, num_gates: {num_gates}, time_taken: {time_taken} s")
    save_data(result_times_list, simulation_time_breakdown, time_taken, i, num_gates, benchmark)
    return result

result = run_benchmarks()
