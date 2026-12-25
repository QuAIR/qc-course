# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""密度矩阵的纯度与玻恩规则。

纯度是 Tr(rho^2)。纯态纯度为 1，单比特最大混合态 I/2 的纯度为 0.5。
投影测量概率是 Tr(rho Pi)。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


def pure_density(theta: float, phi: float) -> np.ndarray:
    """由布洛赫角制备纯态密度矩阵。"""
    circ = tc.Circuit(1)
    circ.ry(0, theta=float(theta))
    circ.rz(0, theta=float(phi))
    psi = np.asarray(circ.state(), dtype=np.complex128).reshape(-1)
    return np.outer(psi, np.conjugate(psi))


# region purity_and_born
def purity(rho: np.ndarray) -> float:
    """计算密度矩阵纯度 Tr(rho^2)。"""
    mat = np.asarray(rho, dtype=np.complex128)
    return float(np.real(np.trace(mat @ mat)))

def born_probability(rho: np.ndarray, projector: np.ndarray) -> float:
    """计算投影测量概率 Tr(rho Pi)。"""
    left = np.asarray(rho, dtype=np.complex128)
    right = np.asarray(projector, dtype=np.complex128)
    return float(np.real(np.trace(left @ right)))
# endregion purity_and_born


def demo() -> dict:
    """返回纯态、系综和最大混合态的纯度与测量概率。"""
    zero = pure_density(0.0, 0.0)
    one = pure_density(float(np.pi), 0.0)
    plus = pure_density(float(np.pi) / 2.0, 0.0)
    ensemble = 0.3 * zero + 0.7 * one
    mixed = np.eye(2, dtype=np.complex128) / 2.0
    return {
        "纯态纯度": purity(plus),
        "系综纯度": purity(ensemble),
        "最大混合纯度": purity(mixed),
        "纯态测量概率": born_probability(plus, zero),
        "系综测量概率": born_probability(ensemble, zero),
        "混合态测量概率": born_probability(mixed, zero),
    }
