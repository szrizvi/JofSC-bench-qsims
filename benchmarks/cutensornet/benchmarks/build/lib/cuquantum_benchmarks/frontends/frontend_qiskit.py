# Copyright (c) 2021-2024, NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: BSD-3-Clause

from math import pi

try:
    import qiskit
    if hasattr(qiskit, "__version__") and qiskit.__version__ >= "1.0.0":
        from qiskit.circuit.library import UnitaryGate
    else:
        from qiskit.extensions import UnitaryGate
except ImportError:
    qiskit = UnitaryGate = None

from .frontend import Frontend


class Qiskit(Frontend):

    def __init__(self, nqubits, config):
        if qiskit is None:
            raise RuntimeError("qiskit is not installed")

        self.nqubits = nqubits
        self.config = config

    def generateCircuit(self, gateSeq):
        last_g = gateSeq[-1]
        assert last_g.id == "measure"  # TODO: relax this?
        qr = qiskit.QuantumRegister(self.nqubits)
        cr = qiskit.ClassicalRegister(len(last_g.targets))
        circuit = qiskit.QuantumCircuit(qr, cr)

        for g in gateSeq:

            if g.id == 'h':
                inst = circuit.h(g.targets)

            elif g.id == 'x':
                inst = circuit.x(g.targets)

            elif g.id == 'cnot':
                inst = circuit.cx(g.controls, g.targets)

            elif g.id == 'cz':
                inst = circuit.cz(g.controls, g.targets)

            elif g.id == 'rz':
                inst = circuit.rz(g.params, g.targets)

            elif g.id == 'rx':
                inst = circuit.rx(g.params, g.targets)

            elif g.id == 'ry':
                inst = circuit.ry(g.params, g.targets)

            elif g.id == 'czpowgate':
                inst = circuit.cp(pi*g.params, g.controls, g.targets)
            
            elif g.id == 'crz':
                inst = circuit.crz(g.params, g.controls, g.targets)
            
            elif g.id == 'cp':
                inst = circuit.cp(g.params, g.controls, g.targets)
            
            elif g.id == 'p':
                inst = circuit.p(g.params, g.targets)

            elif g.id == 'swap':
                inst = circuit.swap(*g.targets)

            elif g.id == 'cu':
                U_gate = UnitaryGate(g.matrix, g.name).control(1)
                inst = circuit.append(U_gate, [g.controls]+g.targets[::-1])

            elif g.id == 'u':
                # TODO: give the gate a name?
                U_gate = UnitaryGate(g.matrix)
                inst = circuit.append(U_gate, g.targets[::-1])

            elif g.id == 'measure':
                inst = circuit.measure(g.targets, g.targets)
            
            elif g.id == 'reset':
                inst = circuit.reset(g.targets)

            else:
                print("hello ??")
                raise NotImplementedError(f"The gate type {g.id} is not defined")
            
            if hasattr(g, "condition") and g.condition is not None:
                print(f"Applying condition {g.condition} to gate {g.id}")
                bit_index, value = g.condition
                inst.c_if(cr[bit_index], value)
        
        return circuit
