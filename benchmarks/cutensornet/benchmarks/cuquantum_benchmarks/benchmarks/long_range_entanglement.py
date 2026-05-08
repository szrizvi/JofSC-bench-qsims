from .benchmark import Benchmark
from .._utils import Gate
import os
import random
import numpy as np


class LongRange(Benchmark):

    single_qubit_gates = ['h', 'x', 'rz', 'ry', 'rz']

    @staticmethod
    def generateGatesSequence(nqubits, config):

        
        circuit = LongRange._custom_component(nqubits)
        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit

    # def _custom_component(nqubits):
    #     NUM_ITERS = int(os.getenv("NUM_ITERS", "1"))
    #     custom_circ = []
    #     print(NUM_ITERS)
    #     for _ in range(NUM_ITERS * 100):
    #         for ctrl in range(3):
    #             for target in range(nqubits - 1, nqubits - 4, -1):
    #             # print(q)
    #                 custom_circ.append(Gate(id='cnot', controls=ctrl, targets=target))
    #                 custom_circ.append(Gate(id='cnot', controls=target, targets=ctrl))
    #     return custom_circ


    def _add_random_single_qubit_gate(custom_circ, qbit):
        single_qubit_gates = LongRange.single_qubit_gates
        gate_index = np.random.randint(0, len(single_qubit_gates))

        if gate_index < 2:
            custom_circ.append(Gate(id=single_qubit_gates[gate_index], targets=qbit))
        else: 
            angle = np.random.uniform(0, 2 * np.pi)
            custom_circ.append(Gate(id=single_qubit_gates[gate_index], params=angle, targets=qbit))

    def _custom_component(nqubits):
        NUM_ITERS = int(os.getenv("NUM_ITERS", "1"))
        custom_circ = []
        long_range_min = nqubits // 2   # require at least this separation

        for _ in range(NUM_ITERS):
            for ctrl in range(nqubits):
                for _ in range(nqubits):  # about nqubits targets per ctrl
                    # pick a target far from ctrl
                    while True:
                        target = random.randrange(nqubits)
                        if target != ctrl and abs(target - ctrl) >= long_range_min:
                            break

                    for qbit in [ctrl, target]:
                        LongRange._add_random_single_qubit_gate(custom_circ, qbit)

                    custom_circ.append(Gate(id='cnot', controls=ctrl, targets=target))

                    for qbit in [ctrl, target]:
                        LongRange._add_random_single_qubit_gate(custom_circ, qbit)

        return custom_circ

