# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""E91 纠缠量子密钥分发与截获重发攻击。"""

from __future__ import annotations

import numpy as np

from example.utils import sample_bitstrings, tc

SEED = 602
A_ANGLES = (0.0, np.pi / 4.0, np.pi / 2.0)
B_ANGLES = (np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
KEY_PAIRS = ((1, 0), (2, 1))
CHSH_TERMS = ((0, 0, 1.0), (0, 2, -1.0), (2, 0, 1.0), (2, 2, 1.0))

_SQRT_HALF = np.sqrt(0.5)
_PROJ_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
_PROJ_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_PROJ_PLUS = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
_PROJ_MINUS = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128)
EVE_KRAUS = [
    _SQRT_HALF * _PROJ_0,
    _SQRT_HALF * _PROJ_1,
    _SQRT_HALF * _PROJ_PLUS,
    _SQRT_HALF * _PROJ_MINUS,
]


def correlator(probs: np.ndarray) -> float:
    """由四个计算基概率计算双方结果的关联。"""
    same = float(probs[0] + probs[3])
    return same - (1.0 - same)


# region e91_setting_probs
def e91_setting_probs(with_eve: bool) -> np.ndarray:
    """预计算九组测量设定下四个计算基结果的精确概率。"""
    out = np.zeros((3, 3, 4), dtype=np.float64)
    for i, ang_a in enumerate(A_ANGLES):
        for j, ang_b in enumerate(B_ANGLES):
            circ = tc.DMCircuit(2) if with_eve else tc.Circuit(2)
            circ.h(0)
            circ.cnot(0, 1)
            if with_eve:
                circ.general_kraus(EVE_KRAUS, 1)
            circ.ry(0, theta=-float(ang_a))
            circ.ry(1, theta=-float(ang_b))
            state = np.asarray(circ.state(), dtype=np.complex128)
            raw = np.real(np.diag(state)) if with_eve else np.abs(state.ravel()) ** 2
            total = float(np.sum(raw))
            out[i, j] = np.clip(raw, 0.0, None) / total
    return out
# endregion e91_setting_probs


def _metrics(total: np.ndarray, same: np.ndarray) -> dict:
    """由各设定的符合计数汇总密钥长度、误码率与 CHSH 值。"""
    def corr(i: int, j: int) -> float:
        count = float(total[i, j])
        if count == 0.0:
            return 0.0
        return (2.0 * float(same[i, j]) - count) / count

    key_n = 0.0
    key_same = 0.0
    for i, j in KEY_PAIRS:
        key_n += float(total[i, j])
        key_same += float(same[i, j])
    qber = 0.0 if key_n == 0.0 else 1.0 - key_same / key_n
    chsh = 0.0
    for i, j, sign in CHSH_TERMS:
        chsh += sign * corr(i, j)
    return {"密钥长度": int(key_n), "误码率": float(qber), "CHSH值": float(chsh)}


# region simulate_e91
def simulate_e91(with_eve: bool, shots: int = 9000, seed: int = SEED) -> dict:
    """按固定种子采样 E91，返回密钥长度、误码率与 CHSH 值。"""
    rng = np.random.default_rng(seed)
    table = e91_setting_probs(with_eve)
    choices = rng.integers(0, 3, size=(shots, 2))
    same = np.zeros((3, 3), dtype=np.float64)
    total = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            nshot = int(np.sum((choices[:, 0] == i) & (choices[:, 1] == j)))
            total[i, j] = nshot
            counts = sample_bitstrings(table[i, j], nshot, rng, 2)
            for bits, cnt in counts.items():
                same[i, j] += cnt * int(bits[0] == bits[1])
    return _metrics(total, same)
# endregion simulate_e91


def lab() -> dict:
    """比较无窃听与截获重发攻击下的密钥长度、误码率与 CHSH 值。"""
    return {"无窃听": simulate_e91(False), "有窃听": simulate_e91(True)}


def demo() -> dict:
    """演示无窃听时 E91 的 CHSH 违背与低误码率。"""
    return simulate_e91(False)
