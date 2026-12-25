# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第八讲 Grover 搜索：16 个条目中的单个标记项。"""

from __future__ import annotations

import numpy as np

from example.utils import tc

TARGET = "1011"


# region grover_iteration
def grover_iteration(circuit: tc.Circuit, target: str, n: int = 4) -> None:
    """对标记项施加相位翻转，再作用 Grover 扩散算子。"""
    index = int(target, 2)
    dim = 1 << n
    oracle = np.ones(dim, dtype=np.complex128)
    oracle[index] = -1.0
    circuit.any(*range(n), unitary=np.diag(oracle))
    for qubit in range(n):
        circuit.h(qubit)
    diffuser = -np.ones(dim, dtype=np.complex128)
    diffuser[0] = 1.0
    circuit.any(*range(n), unitary=np.diag(diffuser))
    for qubit in range(n):
        circuit.h(qubit)
# endregion grover_iteration


def success_probabilities(target: str = TARGET, n: int = 4, max_k: int = 4) -> list[float]:
    """从均匀叠加出发，计算 1 到 max_k 次迭代后的成功概率。"""
    marked = int(target, 2)
    values: list[float] = []
    for steps in range(1, max_k + 1):
        circuit = tc.Circuit(n)
        for qubit in range(n):
            circuit.h(qubit)
        for _ in range(steps):
            grover_iteration(circuit, target, n)
        state = np.asarray(circuit.state())
        values.append(float(abs(state[marked]) ** 2))
    return values


def optimal_iteration(target: str = TARGET, n: int = 4) -> int:
    """在 1 到 4 次迭代中返回成功概率最大的次数。"""
    values = success_probabilities(target, n=n, max_k=4)
    return 1 + max(range(len(values)), key=lambda idx: values[idx])


def demo() -> dict[str, list[float] | int | str]:
    """演示四比特单标记 Grover 搜索的成功概率。"""
    values = success_probabilities(TARGET, 4, 4)
    return {
        "标记项": TARGET,
        "成功概率": values,
        "最优迭代": 1 + max(range(len(values)), key=lambda idx: values[idx]),
    }
