# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""Werner 态的部分转置负度与两比特并发度。"""

from __future__ import annotations

import numpy as np

from example.utils import tc

PAULI_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)


def werner_state(p: float) -> np.ndarray:
    """构造可见度参数为 p 的 Phi 加型 Werner 态。"""
    bell = np.zeros(4, dtype=np.complex128)
    bell[0] = 1.0 / np.sqrt(2.0)
    bell[3] = 1.0 / np.sqrt(2.0)
    proj = np.outer(bell, bell.conj())
    return float(p) * proj + (1.0 - float(p)) * np.eye(4, dtype=np.complex128) / 4.0


def concurrence(rho: np.ndarray) -> float:
    """用 Wootters 公式计算两比特并发度。"""
    yy = np.kron(PAULI_Y, PAULI_Y)
    tilde = yy @ np.conj(rho) @ yy
    vals = np.sqrt(np.clip(np.real(np.linalg.eigvals(rho @ tilde)), 0.0, None))
    ordered = np.sort(vals)[::-1]
    return float(max(0.0, ordered[0] - ordered[1] - ordered[2] - ordered[3]))


# region werner_ppt_negativity
def werner_ppt_negativity(p: float) -> dict:
    """计算 Werner 态的部分转置负度与两比特并发度。"""
    rho = werner_state(p)
    rho_pt = tc.quantum.partial_transpose(rho, transposed_sites=[1])
    rho_pt = np.asarray(rho_pt, dtype=np.complex128)
    herm = 0.5 * (rho_pt + rho_pt.conj().T)
    vals = np.linalg.eigvalsh(herm)
    negativity = float(np.sum(np.abs(vals[vals < 0.0])))
    return {"负度": negativity, "并发度": concurrence(rho)}
# endregion werner_ppt_negativity


def demo() -> dict:
    """演示 Werner 态在可分与纠缠两侧的负度。"""
    points = {}
    for label, value in (("0.2", 0.2), ("1/3", 1.0 / 3.0), ("0.5", 0.5), ("1", 1.0)):
        points[label] = werner_ppt_negativity(value)
    return {"各参数": points}
