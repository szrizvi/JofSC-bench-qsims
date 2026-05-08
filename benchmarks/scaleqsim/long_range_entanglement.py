import cirq
import qsimcirq
import numpy as np
import time
import random
import sys
import os
single_qubit_gates = ["h", "x"]  # same as Qiskit logic

def _add_random_single_qubit_gate(circuit, qubit):
    gate_index = np.random.randint(0, len(single_qubit_gates))

    if gate_index == 0:
        circuit.append(cirq.H(qubit))
    else:
        circuit.append(cirq.X(qubit))


def long_range_entanglement(nqubits):

    qr = [cirq.NamedQubit(f"q{i}") for i in range(nqubits)]

    circuit = cirq.Circuit()
    num_gates = 0
    long_range_min = nqubits // 2

    for ctrl in range(nqubits):
        for _ in range(nqubits):   # same: ~nqubits targets per ctrl
            # pick a long-range target
            target = (ctrl + long_range_min) % nqubits

            if target == ctrl:
                continue

            ctrl_q = qr[ctrl]
            target_q = qr[target]

            for qbit in [ctrl_q, target_q]:
                _add_random_single_qubit_gate(circuit, qbit)
                num_gates += 1

            circuit.append(cirq.CNOT(ctrl_q, target_q))
            num_gates += 1

            for qbit in [ctrl_q, target_q]:
                _add_random_single_qubit_gate(circuit, qbit)
                num_gates += 1

    circuit.append(cirq.measure(*qr, key="m"))

    return circuit

circuit = long_range_entanglement((int(os.environ.get("NQUBITS", "0"))))
gpu_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=0, max_fused_gate_size=4, verbosity=4)
qsim_simulator = qsimcirq.QSimSimulator(qsim_options=gpu_options)
#initial_state = np.zeros((2**32,), dtype=np.complex64)

start = time.time()
try:
    qsim_simulator.simulate(circuit, initial_state=0)
except ValueError as e:
    print(f"Warning: Skipping postprocessing due to numpy reshape error: {e}")
total_time = time.time() - start
print("LR total time taken: ", total_time)
sys.stdout.flush()