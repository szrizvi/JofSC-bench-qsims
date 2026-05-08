# Imports from Qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import GroverOperator
from qiskit.circuit.library.generalized_gates import MCMTGate
from qiskit.circuit.library.standard_gates import ZGate
from qiskit.transpiler.passes import Unroll3qOrMore
from qiskit import transpile

import random
from .benchmark import Benchmark
from .._utils import Gate

 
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
        qc.compose(MCMTGate(ZGate(), num_qubits - 1, 1), inplace=True)
        if zero_inds:
            qc.x(zero_inds)

    return qc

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

class GroverQiskit(Benchmark):

    single_qubit_gates = ['h', 'x', 'rz', 'ry', 'rz']

    @staticmethod
    def generateGatesSequence(nqubits, config):
        qc = GroverQiskit._custom_component(nqubits)
        circuit = []
        for instr, qargs, _ in qc.data:
            targets = [q._index for q in qargs]

            if instr.name == 'cx':
                if targets[0] == targets[1]:
                    continue
                circuit.append(
                    Gate(
                        id='cnot',
                        controls=[targets[0]],
                        targets=[targets[1]]
                    )
                )
            elif instr.name == 'crz':
                if targets[0] == targets[1]:
                    continue
                circuit.append(
                    Gate(
                        id='crz',
                        controls=[targets[0]],
                        targets=[targets[1]],
                        params=instr.params[0] if instr.params else None
                    )
                )
            
            elif instr.name == 'u':
                circuit.append(
                    Gate(
                        id=instr.name,
                        targets=targets,
                        matrix=instr.to_matrix()
                    )
                )
            else:
                circuit.append(
                    Gate(
                        id=instr.name,
                        targets=targets,
                        params=instr.params[0] if instr.params else None
                    )
                )

        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit

    def _custom_component(nqubits):
        grover_circuit = QuantumCircuit(nqubits)
        grover_circuit = initialize_s(grover_circuit, range(nqubits))

        grover_circuit.append(grover_oracle([generate_random_binary_string(nqubits)]), range(nqubits))
        grover_circuit.append(diffuser(nqubits), range(nqubits))
        
        grover_circuit = transpile(grover_circuit, basis_gates=["h", "x", "rz", "ry", "rx", "crz", "cx", "u", "cu", "swap"])
        return grover_circuit

# instance = GroverQiskit()
# instance.generateGatesSequence(4, {'measure': True})