from .benchmark import Benchmark
from .._utils import Gate
import numpy as np
import os
NUM_ITERS = int(os.getenv("NUM_ITERS", "1"))

class ConditionalGates(Benchmark):

    single_qubit_gates = ['h', 'x', 'rz', 'ry', 'rz']

    @staticmethod
    def generateGatesSequence(nqubits, config):
        circuit = ConditionalGates._custom_component(nqubits)
        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit
    
    def _add_random_single_qubit_gate(custom_circ, qbit):
        single_qubit_gates = ConditionalGates.single_qubit_gates
        gate_index = np.random.randint(0, len(single_qubit_gates))

        if gate_index < 2:
            custom_circ.append(Gate(id=single_qubit_gates[gate_index], targets=qbit))
        else: 
            angle = np.random.uniform(0, 2 * np.pi)
            custom_circ.append(Gate(id=single_qubit_gates[gate_index], params=angle, targets=qbit))

    def _custom_component(nqubits):
        
        custom_circ = []
        for _ in range(NUM_ITERS):
            for qbit in range(nqubits - 1):
                # if ctrl == nqubits // 2:
                #     custom_circ.append(Gate(id='reset', targets=ctrl))
                #     custom_circ.append(Gate(id='measure', targets=ctrl))
                #     custom_circ.append(Gate(id='h', targets=ctrl, condition=(ctrl, 1)))
                # for target in range(nqubits - 1):
                    # if target == ctrl:
                    #     continue

                ConditionalGates._add_random_single_qubit_gate(custom_circ, qbit)
                custom_circ.append(Gate(id='cnot', controls=qbit, targets=qbit+1))
                ConditionalGates._add_random_single_qubit_gate(custom_circ, qbit+1)

            custom_circ.append(Gate(id='measure', targets=NUM_ITERS))
            custom_circ.append(Gate(id=ConditionalGates.single_qubit_gates[np.random.randint(0,2)], targets=NUM_ITERS))
        return custom_circ