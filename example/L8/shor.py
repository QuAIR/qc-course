# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第八讲 Shor 算法：模 15 的 7 次幂相位估计与连分数求因子。"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from example.L8.qft import apply_inverse_qft
from example.utils import tc

MODULUS = 15
BASE = 7
COUNT_QUBITS = 8
WORK_QUBITS = 4


def _multiply_matrix(factor: int) -> np.ndarray:
    """构造模 15 乘法置换：y 映到 (factor*y) mod 15，基矢 15 保持不变。"""
    matrix = np.zeros((16, 16), dtype=np.complex128)
    for value in range(MODULUS):
        matrix[(factor * value) % MODULUS, value] = 1.0
    matrix[MODULUS, MODULUS] = 1.0
    return matrix


def _controlled_factor(factor: int) -> np.ndarray:
    """构造控制比特为最高位的 32 维块对角受控模乘矩阵。"""
    block = np.zeros((32, 32), dtype=np.complex128)
    block[:16, :16] = np.eye(16, dtype=np.complex128)
    block[16:, 16:] = _multiply_matrix(factor)
    return block


# region controlled_mod_mult
def controlled_mod_mult(circuit: tc.Circuit) -> None:
    """对计数比特施加 a 的模 N 受控乘法，再做逆量子傅里叶变换。"""
    for qubit in range(COUNT_QUBITS):
        power = 2 ** (COUNT_QUBITS - 1 - qubit)
        factor = pow(BASE, power, MODULUS)
        circuit.any(qubit, 8, 9, 10, 11, unitary=_controlled_factor(factor))
    apply_inverse_qft(circuit, COUNT_QUBITS)
# endregion controlled_mod_mult


def shor_circuit() -> tc.Circuit:
    """构造 N=15、a=7、8 个计数比特与 4 个工作比特的 Shor 线路。"""
    circuit = tc.Circuit(COUNT_QUBITS + WORK_QUBITS)
    circuit.x(11)
    for qubit in range(COUNT_QUBITS):
        circuit.h(qubit)
    controlled_mod_mult(circuit)
    return circuit


def counting_probabilities(state: np.ndarray) -> np.ndarray:
    """对工作寄存器求和，得到计数寄存器的边缘概率。"""
    probs = np.zeros(1 << COUNT_QUBITS, dtype=np.float64)
    for idx, amp in enumerate(np.asarray(state)):
        probs[idx >> WORK_QUBITS] += float(abs(amp) ** 2)
    return probs


# region continued_fraction_factor
def continued_fraction_factor(measure: int) -> tuple[int, tuple[int, int]]:
    """由计数读数的连分数恢复阶，并求出两个因子。"""
    ratio = Fraction(int(measure), 1 << COUNT_QUBITS).limit_denominator(MODULUS)
    order = int(ratio.denominator)
    half = BASE ** (order // 2)
    return order, (math.gcd(half - 1, MODULUS), math.gcd(half + 1, MODULUS))
# endregion continued_fraction_factor


def demo() -> dict[str, dict[str, float] | float | int | tuple[int, int]]:
    """演示 15 的 Shor 分解：四个峰值、阶与因子。"""
    probs = counting_probabilities(np.asarray(shor_circuit().state()))
    order64, factors64 = continued_fraction_factor(64)
    order192, factors192 = continued_fraction_factor(192)
    peaks = {str(item): float(probs[item]) for item in (0, 64, 128, 192)}
    return {
        "峰值概率": peaks,
        "概率和": float(sum(peaks.values())),
        "读数64的阶": order64,
        "读数192的阶": order192,
        "因子": factors64,
        "读数192因子": factors192,
    }
