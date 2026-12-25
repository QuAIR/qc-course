# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第七讲 Simon 算法：二对一预言机、测量分布与 GF(2) 消元。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from example.utils import tc

SEED = 703
SIMON_SECRETS = ("110", "101", "011", "111")


def hidden_period_table(n: int, secret: str) -> list[int]:
    """构造周期为 secret 的二对一函数，输出取两原像中的较小整数。"""
    if len(secret) != n or any(bit not in "01" for bit in secret):
        raise ValueError("周期必须是长度为n的比特串")
    hidden = int(secret, 2)
    if hidden == 0:
        raise ValueError("周期不能为全零")
    return [min(pattern, pattern ^ hidden) for pattern in range(1 << n)]


def _oracle_matrix(n: int, table: Sequence[int]) -> np.ndarray:
    """构造 2n 比特标准预言机，把 |x>|y> 映到 |x>|y xor f(x)>。"""
    dim = 1 << (2 * n)
    unitary = np.zeros((dim, dim), dtype=np.complex128)
    for pattern, image in enumerate(table):
        for output in range(1 << n):
            src = (pattern << n) | output
            dst = (pattern << n) | (output ^ int(image))
            unitary[dst, src] = 1.0
    return unitary


def _bits(value: int, width: int) -> list[int]:
    """把整数写成最高有效位在前的 0/1 列表。"""
    return [(value >> (width - 1 - idx)) & 1 for idx in range(width)]


def _join(bits: Sequence[int]) -> str:
    """把最高有效位在前的 0/1 列表拼成比特串。"""
    return "".join(str(bit) for bit in bits)


def _rref(rows: list[list[int]], width: int) -> tuple[list[list[int]], list[int]]:
    """计算 GF(2) 行阶梯形，并返回非零行与主元列。"""
    if not rows:
        return [], []
    matrix = [row[:] for row in rows]
    pivots: list[int] = []
    row_idx = 0
    for col in range(width):
        pivot = None
        for candidate in range(row_idx, len(matrix)):
            if matrix[candidate][col] == 1:
                pivot = candidate
                break
        if pivot is None:
            continue
        matrix[row_idx], matrix[pivot] = matrix[pivot], matrix[row_idx]
        for other in range(len(matrix)):
            if other != row_idx and matrix[other][col] == 1:
                matrix[other] = [a ^ b for a, b in zip(matrix[other], matrix[row_idx])]
        pivots.append(col)
        row_idx += 1
        if row_idx == len(matrix):
            break
    nonzero = [row for row in matrix if any(row)]
    return nonzero, pivots


def _rank(rows: list[list[int]], width: int) -> int:
    """返回 GF(2) 行向量组的秩。"""
    return len(_rref(rows, width)[1])


def _nullvector(rows: list[list[int]], width: int) -> list[int]:
    """在秩为 width-1 时返回唯一非零零空间向量。"""
    matrix, pivots = _rref(rows, width)
    free = [col for col in range(width) if col not in set(pivots)]
    if len(free) != 1:
        raise RuntimeError("零空间维数不是1")
    solution = [0] * width
    solution[free[0]] = 1
    for row, col in zip(matrix, pivots):
        acc = 0
        for idx in range(width):
            if idx != col:
                acc ^= row[idx] & solution[idx]
        solution[col] = acc
    return solution


def _normalized(probs: np.ndarray) -> np.ndarray:
    """裁掉数值噪声后重新归一化概率向量。"""
    clipped = np.clip(np.real(np.asarray(probs, dtype=np.float64)), 0.0, None)
    clipped[clipped < 1e-12] = 0.0
    total = float(np.sum(clipped))
    if total <= 0.0:
        raise ValueError("概率分布为空")
    return clipped / total


def forbidden_probability(probs: np.ndarray, secret: str) -> float:
    """返回与隐藏周期模 2 点积为 1 的结果上的最大概率。"""
    hidden = int(secret, 2)
    worst = 0.0
    for outcome, prob in enumerate(np.real(np.asarray(probs))):
        if bin(outcome & hidden).count("1") % 2 == 1:
            worst = max(worst, float(prob))
    return worst


# region simon_circuit
def simon_circuit(n: int, secret: str) -> np.ndarray:
    """运行 Simon 线路并返回第一寄存器的概率分布。"""
    table = hidden_period_table(n, secret)
    circuit = tc.Circuit(2 * n)
    for qubit in range(n):
        circuit.h(qubit)
    circuit.any(*range(2 * n), unitary=_oracle_matrix(n, table))
    for qubit in range(n):
        circuit.h(qubit)
    state = np.asarray(circuit.state())
    probs = np.zeros(1 << n, dtype=np.float64)
    for idx, amp in enumerate(state):
        probs[idx >> n] += float(abs(amp) ** 2)
    return probs
# endregion simon_circuit


# region gf2_solve_period
def gf2_solve_period(probs: np.ndarray, rng: np.random.Generator) -> tuple[str, int]:
    """采样第一寄存器并用 GF(2) 高斯消元恢复唯一非零周期。"""
    width = len(probs).bit_length() - 1
    dist = _normalized(probs)
    rows: list[list[int]] = []
    queries = 0
    while _rank(rows, width) < width - 1:
        queries += 1
        if queries > 32 * width:
            raise RuntimeError("采样未能凑够满秩方程")
        outcome = int(rng.choice(len(dist), p=dist))
        rows.append(_bits(outcome, width))
    return _join(_nullvector(rows, width)), queries
# endregion gf2_solve_period


def demo() -> dict[str, str | int | float]:
    """演示 n=3、周期 110 的 Simon 分布与一次周期恢复。"""
    secret = "110"
    probs = simon_circuit(3, secret)
    found, queries = gf2_solve_period(probs, np.random.default_rng(SEED))
    return {
        "比特数": 3,
        "秘密串": secret,
        "恢复周期": found,
        "查询次数": queries,
        "非法结果最大概率": forbidden_probability(probs, secret),
    }


def lab(trials: int = 100) -> dict[str, int | dict[str, float] | bool]:
    """对每个隐藏周期重复试验，报告平均查询次数。"""
    averages: dict[str, float] = {}
    all_ok = True
    for secret in SIMON_SECRETS:
        probs = simon_circuit(3, secret)
        total = 0
        hidden = int(secret, 2)
        for trial in range(trials):
            rng = np.random.default_rng(SEED + trial * 17 + hidden)
            found, queries = gf2_solve_period(probs, rng)
            total += queries
            if found != secret:
                all_ok = False
        averages[secret] = total / trials
    return {
        "试验次数": trials,
        "各周期平均查询": averages,
        "全部恢复正确": all_ok,
    }
