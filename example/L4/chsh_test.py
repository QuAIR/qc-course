# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""Werner 态上的量子 CHSH 关联。"""

from __future__ import annotations

import numpy as np

from example.L4.entanglement import werner_state

PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _expectation(rho: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """计算两体观测量的期望值。"""
    operator = np.kron(left, right)
    return float(np.real(np.trace(rho @ operator)))


# region chsh_correlator
def chsh_correlator(p: float) -> float:
    """计算可见度为 p 的 Werner 态上的最优 CHSH 关联值。"""
    rho = werner_state(p)
    bob0 = (PAULI_Z + PAULI_X) / np.sqrt(2.0)
    bob1 = (PAULI_Z - PAULI_X) / np.sqrt(2.0)
    e00 = _expectation(rho, PAULI_Z, bob0)
    e01 = _expectation(rho, PAULI_Z, bob1)
    e10 = _expectation(rho, PAULI_X, bob0)
    e11 = _expectation(rho, PAULI_X, bob1)
    return float(e00 + e01 + e10 - e11)
# endregion chsh_correlator


def demo() -> dict:
    """演示 Bell 态达到 Tsirelson 界，而低可见度落回经典界内。"""
    return {
        "p=1": chsh_correlator(1.0),
        "p=0.7": chsh_correlator(0.7),
        "量子上界": float(2.0 * np.sqrt(2.0)),
    }
