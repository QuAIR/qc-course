# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""迹距离在退极化信道下的数据处理不等式。"""

from __future__ import annotations

import numpy as np

from example.L3.distance import random_density
from example.utils import tc

SEED = 303


# region contractivity_check
def contractivity_check(
    num_pairs: int = 50, noise: float = 0.3, seed: int = SEED
) -> dict:
    """用 DMCircuit 退极化信道检验随机态对的迹距离单调性。"""
    def apply_noise(state: np.ndarray) -> np.ndarray:
        circuit = tc.DMCircuit(1, dminputs=np.asarray(state, dtype=np.complex128))
        circuit.depolarizing(0, px=noise / 4.0, py=noise / 4.0, pz=noise / 4.0)
        return np.asarray(circuit.densitymatrix(), dtype=np.complex128)
    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.real(tc.quantum.trace_distance(a, b, eps=0.0)))

    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(num_pairs):
        rho = random_density(rng, pure=bool(rng.random() < 0.5))
        sigma = random_density(rng, pure=bool(rng.random() < 0.5))
        gap = distance(apply_noise(rho), apply_noise(sigma)) - distance(rho, sigma)
        worst = max(worst, gap)
    return {"对数": num_pairs, "全部单调": bool(worst <= 1e-12), "最大超出": worst}
# endregion contractivity_check


def demo() -> dict:
    """演示退极化信道不能增大迹距离。"""
    return contractivity_check()
