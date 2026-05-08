from .benchmark import Benchmark
from .._utils import Gate


class NN(Benchmark):

    @staticmethod
    def generateGatesSequence(nqubits, config):
        circuit = NN._nn_component(nqubits)
        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit

    def _nn_component(nqubits):
        nn = []
        for _ in range(10):
            for q in range(nqubits - 1):
                nn.append(Gate(id='cnot', controls=q, targets=q + 1))
        return nn