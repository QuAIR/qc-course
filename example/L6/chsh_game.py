# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""CHSH 博弈的经典穷举与最优量子策略。"""

from __future__ import annotations

import numpy as np

from example.utils import sample_bitstrings, tc

SEED = 601


# region classical_exhaustive
def classical_exhaustive() -> float:
    """穷举 16 个确定性经典策略并返回最大获胜概率。"""
    best = 0.0
    for bits in range(16):
        a0 = (bits >> 3) & 1
        a1 = (bits >> 2) & 1
        b0 = (bits >> 1) & 1
        b1 = bits & 1
        wins = 0
        for x in (0, 1):
            for y in (0, 1):
                alice = a0 if x == 0 else a1
                bob = b0 if y == 0 else b1
                wins += int((alice ^ bob) == (x & y))
        best = max(best, wins / 4.0)
    return float(best)
# endregion classical_exhaustive


# region chsh_circuit
def chsh_circuit(alice: int, bob: int) -> tc.Circuit:
    """制备贝尔态，再按双方收到的提问旋转各自的测量基。"""
    circuit = tc.Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.ry(0, theta=-0.5 * np.pi * alice)
    circuit.ry(1, theta=(2 * bob - 1) * np.pi / 4.0)
    return circuit
# endregion chsh_circuit


# region quantum_chsh_strategy
def quantum_chsh_strategy(shots: int = 10000, seed: int = SEED) -> dict:
    """采样最优量子 CHSH 策略并返回理论与经验获胜概率。"""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, 4, size=shots)
    wins = 0
    exact = 0.0
    for setting in range(4):
        alice, bob = divmod(setting, 2)
        circuit = chsh_circuit(alice, bob)
        probs = np.real(np.asarray(circuit.probability(), dtype=np.float64))
        good = [k for k in range(4) if ((k // 2) ^ (k % 2)) == (alice & bob)]
        exact += float(sum(probs[k] for k in good))
        nshot = int(np.sum(picks == setting))
        for bits, cnt in sample_bitstrings(probs, nshot, rng, 2).items():
            wins += cnt * int(int(bits, 2) in good)
    return {
        "理论获胜概率": float(np.cos(np.pi / 8.0) ** 2),
        "线路获胜概率": exact / 4.0,
        "采样获胜概率": wins / float(shots),
    }
# endregion quantum_chsh_strategy


def demo() -> dict:
    """对比 CHSH 博弈的经典上界与量子采样获胜率。"""
    report = quantum_chsh_strategy()
    report["经典最大获胜概率"] = classical_exhaustive()
    return report
