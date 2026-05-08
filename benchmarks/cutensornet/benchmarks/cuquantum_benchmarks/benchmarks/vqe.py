# Copyright (c) 2021-2022, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

from .benchmark import Benchmark
import numpy as np
from .._utils import Gate

class VQE(Benchmark):
    """Proxy benchmark of a full VQE application that targets a single iteration
    of the whole variational optimization.

    The benchmark is parameterized by the number of qubits, n. For each value of
    n, we classically optimize the ansatz, sample 3 iterations near convergence,
    and use the sampled parameters to execute the corresponding circuits on the
    QPU. We take the measured energies from these experiments and average their
    values and compute a score based on how closely the experimental results are
    to the noiseless values.
    """

    @staticmethod
    def generateGatesSequence(nqubits, config):
        num_qubits = nqubits
        circuit = VQE.vqe_ansatz(num_qubits, layers=30)
        measure = config['measure']
        if measure:
            circuit.append(Gate(id='measure', targets=list(range(nqubits))))
        return circuit


        
    def vqe_ansatz(qubits, layers=30):
        circuit = []
        n = qubits

        for _ in range(layers):
            # 단일 큐비트 회전 계층
            for q in range(qubits):
                theta = np.random.rand() * 2 * np.pi
                phi = np.random.rand() * 2 * np.pi
                circuit.append(Gate(id='ry', params=theta, targets=q))
                circuit.append(Gate(id='rz', params=phi, targets=q))

            # 엔탱글먼트 계층 (순차 CNOT 체인)
            for i in range(n - 1):
                circuit.append(Gate(id='cnot', controls=i, targets=i+1))

        return circuit

    