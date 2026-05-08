# Built-in modules
import math
import time
import pandas as pd
import sys
 
# Imports from Qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import GroverOperator
from qiskit.circuit.library.generalized_gates import MCMT
from qiskit.circuit.library.standard_gates import ZGate
from qiskit.visualization import plot_distribution
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.primitives import BackendSampler
from qiskit.transpiler.passes import Unroll3qOrMore
from qiskit import transpile
from qiskit import qasm2

import cusvaer
from cusvaer.backends import StatevectorSimulator
 
def grover_oracle(marked_states):
    """Build a Grover oracle for multiple marked states
 
    Here we assume all input marked states have the same number of bits
 
    Parameters:
        marked_states (str or list): Marked states of oracle
 
    Returns:
        QuantumCircuit: Quantum circuit representing Grover oracle
    """
    if not isinstance(marked_states, list):
        marked_states = [marked_states]
    # Compute the number of qubits in circuit
    num_qubits = len(marked_states[0])
 
    qc = QuantumCircuit(num_qubits)
    # Mark each target state in the input list
    for target in marked_states:
        # Flip target bit-string to match Qiskit bit-ordering
        rev_target = target[::-1]
        # Find the indices of all the '0' elements in bit-string
        zero_inds = [
            ind
            for ind in range(num_qubits)
            if rev_target[ind] == "0"
        ]
        # Add a multi-controlled Z-gate with pre- and post-applied X-gates (open-controls)
        # where the target bit-string has a '0' entry
        if zero_inds:
            qc.x(zero_inds)
        qc.compose(MCMT(ZGate(), num_qubits - 1, 1), inplace=True)
        if zero_inds:
            qc.x(zero_inds)

    return qc



# marked_states = ["011", "100"]
 
# oracle = grover_oracle(marked_states)

# grover_op = GroverOperator(oracle)

# optimal_num_iterations = math.floor(
#     math.pi
#     / (4 * math.asin(math.sqrt(len(marked_states) / 2**grover_op.num_qubits)))
# )

# qc = QuantumCircuit(grover_op.num_qubits)
# # Create even superposition of all basis states
# qc.h(range(grover_op.num_qubits))
# # Apply Grover operator the optimal number of times
# qc.compose(grover_op.power(optimal_num_iterations), inplace=True)
# # Measure all qubits
# qc.measure_all()

options = {
  'cusvaer_comm_plugin_type': cusvaer.CommPluginType.MPI_MPICH,  # use MPICH MPI
  'cusvaer_comm_plugin_soname': 'libmpi.so',  # name of the MPI shared library
  'precision': 'single'  # single precision
}

simulator = StatevectorSimulator()
simulator.set_options(**options)
# qc = Unroll3qOrMore()(qc)

# target = simulator.target
# pm = generate_preset_pass_manager(target=target, optimization_level=0)
 
# circuit_isa = pm.run(qc)
# # To run on local simulator:
# #   1. Use the StatevectorSampler from qiskit.primitives instead
# # sampler = BackendSampler(backend=simulator)
# # # sampler.options.default_shots = 10_000
# # result = sampler.run([circuit_isa]).result()
# # dist = result[0].data.meas.get_counts()

# start_time = time.time()
# job = simulator.run(circuit_isa, shots=1024)
# execution_time = time.time() - start_time
# print(f"Execution time: {execution_time} seconds")
# result = job.result().to_dict()

# print(result)

import random

def generate_random_binary_string(n):
    """
    Generates a random binary string of length n.

    Args:
        n: The desired length of the binary string.

    Returns:
        A string representing the random binary sequence.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("Length 'n' must be a non-negative integer.")

    binary_string = ""
    for _ in range(n):
        binary_string += str(random.randint(0, 1))
    return binary_string

def initialize_s(qc, qubits):
    """Apply a H-gate to 'qubits' in qc"""
    for q in qubits:
        qc.h(q)
    return qc

def diffuser(nqubits):
    qc = QuantumCircuit(nqubits)
    # Apply transformation |s> -> |00..0> (H-gates)
    for qubit in range(nqubits):
        qc.h(qubit)
    # Apply transformation |00..0> -> |11..1> (X-gates)
    for qubit in range(nqubits):
        qc.x(qubit)
    # Do multi-controlled-Z gate
    qc.h(nqubits-1)
    qc.mcx(list(range(nqubits-1)), nqubits-1)  # multi-controlled-toffoli
    qc.h(nqubits-1)
    # Apply transformation |11..1> -> |00..0>
    for qubit in range(nqubits):
        qc.x(qubit)
    # Apply transformation |00..0> -> |s>
    for qubit in range(nqubits):
        qc.h(qubit)
    # We will return the diffuser as a gate
    U_s = qc.to_gate()
    U_s.name = "U$_s$"
    return U_s

def make_circuit(n): 
    grover_circuit = QuantumCircuit(n)
    grover_circuit = initialize_s(grover_circuit, range(n))

    grover_circuit.append(grover_oracle([generate_random_binary_string(n)]), range(n))
    grover_circuit.append(diffuser(n), range(n))
    grover_circuit.measure_all()
    print(grover_circuit)
    return grover_circuit

# print(grover_circuit)


def run_circuit(circuit):
    start_time = time.time()
    transpiled_circuit = transpile(circuit, simulator)
    job = simulator.run(transpiled_circuit, shots=1024)
    execution_time = time.time() - start_time
    print(f"Execution time: {execution_time} seconds")
    result = job.result().to_dict()
    return result

def save_data(results, simulation_breakdowns, total_time, nqubits):
    records = []
    row = {"nqubits": nqubits, "total_time_taken": total_time}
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
    times = []
    num_gates_list = []
    n_list = [5, 10, 15, 20, 21, 22, 23]
    for i in n_list:
        print("Running benchmark for", i, "qubits")
        circuit = make_circuit(i)
        circuit = transpile(circuit, basis_gates=["h", "x", "rz", "ry", "u3", "u2", "u1", "rx", "crz", "cx", "cz", "swap"])
        # qasm_str = qasm2.dumps(circuit)
        # with open(f"grover_decomposed_{i}.qasm", "w") as f:
        #     f.write(qasm_str)

        result = run_circuit(circuit)
        time_taken = result['time_taken']
        result_times_list = result['results'][0]['exectime']
        simulation_time_breakdown = result['results'][0]['simulation_breakdowns']
        print(f"Completed {i}-qubit circuit, time taken: {time_taken} seconds")
        save_data(result_times_list, simulation_time_breakdown, time_taken, i)

run_benchmarks()