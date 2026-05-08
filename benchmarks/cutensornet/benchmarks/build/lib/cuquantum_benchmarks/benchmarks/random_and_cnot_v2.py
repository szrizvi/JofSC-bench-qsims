from .benchmark import Benchmark
from .._utils import Gate
import numpy as np
import os
NUM_ITERS = int(os.getenv("NUM_ITERS", "1"))

class RotationalWithCNOT(Benchmark):

    single_qubit_gates = ['h', 'x', 'rz', 'ry', 'rz']

    @staticmethod
    def generateGatesSequence(nqubits, config):
        circuit = RotationalWithCNOT._custom_component(nqubits)
        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit
    
    def _add_random_single_qubit_gate(custom_circ, qbit):
        single_qubit_gates = RotationalWithCNOT.single_qubit_gates
        gate_index = np.random.randint(0, len(single_qubit_gates))

        if gate_index < 2:
            custom_circ.append(Gate(id=single_qubit_gates[gate_index], targets=qbit))
        else: 
            angle = np.random.uniform(0, 2 * np.pi)
            custom_circ.append(Gate(id=single_qubit_gates[gate_index], params=angle, targets=qbit))

    def _custom_component(nqubits):
        # circuit will have random single qubit gate set on ctrl/target qbits before and after cnot gates
        custom_circ = []
        for _ in range(NUM_ITERS):
            for ctrl in range(nqubits):
                for target in range(nqubits):
                    if target == ctrl:
                        continue

                    for qbit in [ctrl, target]:
                        RotationalWithCNOT._add_random_single_qubit_gate(custom_circ, qbit)
                    
                    custom_circ.append(Gate(id='cnot', controls=ctrl, targets=target))

                    for qbit in [ctrl, target]:
                       RotationalWithCNOT._add_random_single_qubit_gate(custom_circ, qbit)
        return custom_circ