# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第八讲量子相位估计：单比特相位门与三比特计数寄存器。"""

from __future__ import annotations

import numpy as np

from example.L8.qft import apply_inverse_qft
from example.utils import tc


# region qpe_circuit
def qpe_circuit(phi: float, count_qubits: int = 3) -> tc.Circuit:
    """对本征态 |1> 做相位估计，计数比特 0 是估计值的最高位。"""
    circuit = tc.Circuit(count_qubits + 1)
    target = count_qubits
    circuit.x(target)
    for qubit in range(count_qubits):
        circuit.h(qubit)
    for qubit in range(count_qubits):
        power = 2 ** (count_qubits - 1 - qubit)
        alpha = 2.0 * np.pi * float(phi) * float(power)
        phase = np.diag([1.0, 1.0, 1.0, np.exp(1j * alpha)])
        circuit.any(qubit, target, unitary=phase)
    apply_inverse_qft(circuit, count_qubits)
    return circuit
# endregion qpe_circuit


def phase_probabilities(phi: float, count_qubits: int = 3) -> dict[str, float]:
    """返回相位估计计数寄存器上每个比特串的概率。"""
    state = np.asarray(qpe_circuit(phi, count_qubits=count_qubits).state())
    probs: dict[str, float] = {}
    for outcome in range(1 << count_qubits):
        prob = 0.0
        for ancilla in range(2):
            prob += float(abs(state[(outcome << 1) | ancilla]) ** 2)
        probs[format(outcome, f"0{count_qubits}b")] = prob
    return probs


def demo() -> dict[str, str | float]:
    """演示精确相位 5/8 与近似相位 1/3 的相位估计。"""
    exact = phase_probabilities(5.0 / 8.0)
    approx = phase_probabilities(1.0 / 3.0)
    return {
        "精确相位比特串": "101",
        "精确相位概率": exact["101"],
        "近似峰值比特串": "011",
        "近似峰值概率": approx["011"],
        "下界4除以pi平方": 4.0 / np.pi**2,
    }
