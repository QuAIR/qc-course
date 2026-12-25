# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第七讲 Deutsch 与 Deutsch-Jozsa 算法。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from example.utils import tc


# region oracle_from_table
def oracle_from_table(circuit: tc.Circuit, table: Sequence[int]) -> np.ndarray:
    """由真值表构造标准比特翻转预言机并作用到线路。"""
    width = len(table)
    n_bits = width.bit_length() - 1
    if width == 0 or (1 << n_bits) != width:
        raise ValueError("真值表长度必须是2的幂")
    dim = 1 << (n_bits + 1)
    unitary = np.zeros((dim, dim), dtype=np.complex128)
    for pattern, image in enumerate(table):
        bit = int(image)
        if bit not in (0, 1):
            raise ValueError("真值表取值只能是0或1")
        for output in range(2):
            src = (pattern << 1) | output
            dst = (pattern << 1) | (output ^ bit)
            unitary[dst, src] = 1.0
    circuit.any(*range(n_bits + 1), unitary=unitary)
    return unitary
# endregion oracle_from_table


# region deutsch_jozsa
def deutsch_jozsa(table: Sequence[int]) -> float:
    """运行 Deutsch-Jozsa 线路并返回输入寄存器全零的概率。"""
    n_bits = len(table).bit_length() - 1
    circuit = tc.Circuit(n_bits + 1)
    circuit.x(n_bits)
    for qubit in range(n_bits + 1):
        circuit.h(qubit)
    oracle_from_table(circuit, table)
    for qubit in range(n_bits):
        circuit.h(qubit)
    state = np.asarray(circuit.state())
    return float(abs(state[0]) ** 2 + abs(state[1]) ** 2)
# endregion deutsch_jozsa


def first_register_distribution(table: Sequence[int]) -> np.ndarray:
    """返回 Deutsch-Jozsa 输入寄存器每个比特串的概率。"""
    n_bits = len(table).bit_length() - 1
    circuit = tc.Circuit(n_bits + 1)
    circuit.x(n_bits)
    for qubit in range(n_bits + 1):
        circuit.h(qubit)
    oracle_from_table(circuit, table)
    for qubit in range(n_bits):
        circuit.h(qubit)
    state = np.asarray(circuit.state())
    probs = np.zeros(1 << n_bits, dtype=np.float64)
    for idx, amp in enumerate(state):
        probs[idx >> 1] += float(abs(amp) ** 2)
    return probs


def demo() -> dict[str, list[float]]:
    """演示 Deutsch 四函数与三比特常函数、平衡函数的全零概率。"""
    deutsch_tables = ([0, 0], [1, 1], [0, 1], [1, 0])
    balanced = (
        [pattern & 1 for pattern in range(8)],
        [(pattern >> 2) & 1 for pattern in range(8)],
        [bin(pattern).count("1") % 2 for pattern in range(8)],
    )
    return {
        "Deutsch全零概率": [deutsch_jozsa(table) for table in deutsch_tables],
        "三比特常函数全零概率": [deutsch_jozsa([0] * 8), deutsch_jozsa([1] * 8)],
        "三比特平衡函数全零概率": [deutsch_jozsa(table) for table in balanced],
        "Deutsch平衡函数全一概率": [
            float(first_register_distribution([0, 1])[1]),
            float(first_register_distribution([1, 0])[1]),
        ],
    }
