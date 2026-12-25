# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""用延迟测量原理实现量子隐形传态。"""

from __future__ import annotations

import numpy as np

from example.utils import state_fidelity, tc

SEED = 402


def target_state(theta: float, phi: float) -> np.ndarray:
    """用与传送线路相同的旋转门制备目标纯态密度矩阵。"""
    circuit = tc.Circuit(1)
    circuit.ry(0, theta=float(theta))
    circuit.rz(0, theta=float(phi))
    vec = np.asarray(circuit.state(), dtype=np.complex128).reshape(2)
    return np.outer(vec, vec.conj())


# region teleport_deferred
def teleport_deferred(theta: float, phi: float) -> np.ndarray:
    """用延迟测量传送单比特纯态，返回 Bob 的约化密度矩阵。"""
    circuit = tc.Circuit(3)
    circuit.ry(0, theta=float(theta))
    circuit.rz(0, theta=float(phi))
    circuit.h(1)
    circuit.cnot(1, 2)
    circuit.cnot(0, 1)
    circuit.h(0)
    circuit.cnot(1, 2)
    circuit.cz(0, 2)
    reduced = tc.quantum.reduced_density_matrix(circuit.state(), cut=[0, 1])
    return np.asarray(reduced, dtype=np.complex128)
# endregion teleport_deferred


def teleport_fidelity(theta: float, phi: float) -> float:
    """计算延迟测量隐形传态对给定纯态的保真度。"""
    sent = teleport_deferred(theta, phi)
    return float(state_fidelity(sent, target_state(theta, phi)))


def check_random_states(num_states: int = 20, seed: int = SEED) -> dict:
    """在随机纯态上检验隐形传态保真度。"""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(num_states):
        theta = float(rng.uniform(0.0, np.pi))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        scores.append(teleport_fidelity(theta, phi))
    return {"态数": num_states, "最小保真度": float(min(scores)), "保真度": scores}


def demo() -> dict:
    """演示随机纯态的量子隐形传态。"""
    report = check_random_states()
    return {"态数": report["态数"], "最小保真度": report["最小保真度"]}
