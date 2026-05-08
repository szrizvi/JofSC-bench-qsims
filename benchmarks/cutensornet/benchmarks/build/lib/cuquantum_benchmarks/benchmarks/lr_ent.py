from .benchmark import Benchmark
from .._utils import Gate


class LR(Benchmark):

    @staticmethod
    def generateGatesSequence(nqubits, config):
        circuit = LR._lr_component(nqubits)
        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit

    def _lr_component(nqubits):
        circuit = []
        
        for _ in range(10):
            long_range_min = nqubits // 2
            num_gates = 0
            for ctrl in range(nqubits):
                if ctrl >= nqubits // 2:
                    long_range_min -= 1
                    break
                # pick a target far from ctrl
                target = (ctrl + long_range_min) % nqubits
                num_gates += 1

                if target == ctrl:
                    continue

                circuit.append(Gate(id='cnot', controls=ctrl, targets=target))
            
            for ctrl in range(nqubits):
                if num_gates >= nqubits - 1:
                    break
                target = (ctrl + long_range_min) % nqubits

                if target == ctrl:
                    continue

                circuit.append(Gate(id='cnot', controls=ctrl, targets=target))
                num_gates += 1

        # circuit.measure_all()
            
        return circuit