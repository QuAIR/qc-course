# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""迹距离、Uhlmann 保真度与 Fuchs-van de Graaf 不等式。"""

from __future__ import annotations

import numpy as np

from example.utils import state_fidelity, tc

SEED = 301


def random_density(rng: np.random.Generator, pure: bool, dim: int = 2) -> np.ndarray:
    """用 Haar 纯态或 Ginibre 混态生成一个密度矩阵。"""
    if pure:
        vec = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        vec = vec / np.linalg.norm(vec)
        rho = np.outer(vec, vec.conj())
    else:
        gin = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = gin @ gin.conj().T
        rho = rho / np.real(np.trace(rho))
    herm = 0.5 * (rho + rho.conj().T)
    return herm / np.real(np.trace(herm))


# region trace_and_fidelity
def trace_and_fidelity(rho: np.ndarray, sigma: np.ndarray) -> dict:
    """计算迹距离、根保真度与平方保真度，并检验 Fuchs-van de Graaf 不等式。"""
    dist = float(np.real(tc.quantum.trace_distance(rho, sigma, eps=0.0)))
    fid = float(state_fidelity(rho, sigma))
    root = float(np.sqrt(max(fid, 0.0)))
    lower = 1.0 - root
    upper = float(np.sqrt(max(1.0 - root * root, 0.0)))
    ok = (dist + 1e-10 >= lower) and (dist <= upper + 1e-10)
    return {"迹距离": dist, "根保真度": root, "平方保真度": fid, "满足不等式": bool(ok)}
# endregion trace_and_fidelity


def check_fuchs_pairs(num_pairs: int = 100, seed: int = SEED) -> dict:
    """检验 100 对 Haar 纯态与 Ginibre 混态是否满足 Fuchs-van de Graaf 不等式。"""
    rng = np.random.default_rng(seed)
    worst = 0.0
    all_ok = True
    for _ in range(num_pairs):
        left_pure = bool(rng.random() < 0.5)
        rho = random_density(rng, pure=left_pure)
        # 每对至少含一个满秩 Ginibre 混态，避免两个纯态贴紧上界时的保真度舍入。
        right_pure = False if left_pure else bool(rng.random() < 0.5)
        sigma = random_density(rng, pure=right_pure)
        report = trace_and_fidelity(rho, sigma)
        lower = 1.0 - report["根保真度"]
        upper = float(np.sqrt(max(1.0 - report["根保真度"] ** 2, 0.0)))
        gap = max(lower - report["迹距离"], report["迹距离"] - upper, 0.0)
        worst = max(worst, gap)
        all_ok = all_ok and bool(report["满足不等式"])
    return {"对数": num_pairs, "全部满足": bool(all_ok), "最大违背": float(worst)}


def demo() -> dict:
    """演示随机态对上的迹距离与 Fuchs-van de Graaf 不等式。"""
    report = check_fuchs_pairs()
    zero = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    one = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    base = trace_and_fidelity(zero, one)
    report["基态迹距离"] = base["迹距离"]
    return report
