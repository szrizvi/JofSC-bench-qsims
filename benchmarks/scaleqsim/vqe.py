import cirq
import qsimcirq
import numpy as np
import time
import os

n_qubits = int(os.environ.get("NQUBITS", "0"))
qubits = cirq.LineQubit.range(n_qubits)

def vqe_ansatz(qubits, layers=30):
    circuit = cirq.Circuit()
    n = len(qubits)

    for _ in range(layers):
        for q in qubits:
            theta = np.random.rand() * 2 * np.pi
            phi = np.random.rand() * 2 * np.pi
            circuit.append(cirq.ry(theta)(q))
            circuit.append(cirq.rz(phi)(q))

        for i in range(n - 1):
            circuit.append(cirq.CNOT(qubits[i], qubits[i + 1]))

    return circuit

vqe_circuit = vqe_ansatz(qubits, layers=30)
print(len(vqe_circuit))

gpu_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=0, verbosity=4)
simulator = qsimcirq.QSimSimulator(qsim_options=gpu_options)

start = time.time()
try:
    result = simulator.simulate(vqe_circuit, initial_state=0)
except ValueError as e:
    print(f"Warning: Skipping postprocessing due to numpy reshape error: {e}")

end = time.time()

print("Runtime:", end - start)
