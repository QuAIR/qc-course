# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""最小错误区分、Pretty Good Measurement 与无歧义态区分。"""

from __future__ import annotations

import numpy as np

from example.utils import sample_bitstrings

SEED = 302


def _born(operator: np.ndarray, rho: np.ndarray) -> float:
    """计算测量算符在给定态上的 Born 概率，并截断到单位区间。"""
    value = float(np.real(np.trace(operator @ rho)))
    return min(1.0, max(0.0, value))


def _sample_two_state(
    rho0: np.ndarray,
    rho1: np.ndarray,
    pi0: np.ndarray,
    pi1: np.ndarray,
    shots: int,
    seed: int,
) -> float:
    """按等先验采样二元 Helstrom 测量，返回经验成功概率。"""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=shots)
    n0 = int(np.sum(labels == 0))
    n1 = shots - n0
    p0_s0 = _born(pi0, rho0)
    p0_s1 = _born(pi0, rho1)
    counts0 = sample_bitstrings(np.array([p0_s0, 1.0 - p0_s0]), n0, rng, 1)
    counts1 = sample_bitstrings(np.array([p0_s1, 1.0 - p0_s1]), n1, rng, 1)
    success = counts0.get("0", 0) + counts1.get("1", 0)
    return success / float(shots)


def _inv_sqrt(rho: np.ndarray) -> np.ndarray:
    """计算密度矩阵的逆平方根，忽略数值零本征值。"""
    vals, vecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    safe = np.where(vals > 1e-12, 1.0 / np.sqrt(vals), 0.0)
    return (vecs * safe) @ vecs.conj().T


def _pgm_success(states: list[np.ndarray], priors: list[float]) -> float:
    """计算纯态系综的 Pretty Good Measurement 成功概率。"""
    rho = np.zeros((states[0].shape[0], states[0].shape[0]), dtype=np.complex128)
    for prior, vec in zip(priors, states):
        rho = rho + prior * np.outer(vec, vec.conj())
    inv_sqrt = _inv_sqrt(rho)
    success = 0.0
    for prior, vec in zip(priors, states):
        amp = np.vdot(vec, inv_sqrt @ vec)
        success += prior * prior * float(np.real(amp * np.conj(amp)))
    return float(success)


def _perp(vec: np.ndarray) -> np.ndarray:
    """返回单比特态在二维空间中的一个正交归一矢量。"""
    ortho = np.array([-np.conj(vec[1]), np.conj(vec[0])], dtype=np.complex128)
    return ortho / np.linalg.norm(ortho)


def _usd_success(psi0: np.ndarray, psi1: np.ndarray) -> tuple[float, float]:
    """构造等先验纯态的 Ivanovic-Dieks-Peres 测量，返回成功概率与确定结果错误率。"""
    orth0 = _perp(psi0)
    orth1 = _perp(psi1)
    gram = np.outer(orth1, orth1.conj()) + np.outer(orth0, orth0.conj())
    scale = 1.0 / float(np.max(np.linalg.eigvalsh(0.5 * (gram + gram.conj().T))))
    elem0 = scale * np.outer(orth1, orth1.conj())
    elem1 = scale * np.outer(orth0, orth0.conj())
    succ0 = _born(elem0, np.outer(psi0, psi0.conj()))
    succ1 = _born(elem1, np.outer(psi1, psi1.conj()))
    err0 = _born(elem1, np.outer(psi0, psi0.conj()))
    err1 = _born(elem0, np.outer(psi1, psi1.conj()))
    success = 0.5 * (succ0 + succ1)
    error = 0.5 * (err0 + err1)
    conclusive = success + error
    rate = 0.0 if conclusive < 1e-15 else error / conclusive
    return float(success), float(rate)


def _minimum_error(rho0: np.ndarray, rho1: np.ndarray) -> float:
    """计算等先验二元态的 Helstrom 最小错误区分成功概率。"""
    delta = 0.5 * (rho0 - rho1)
    evals, evecs = np.linalg.eigh(0.5 * (delta + delta.conj().T))
    pi0 = np.zeros_like(rho0)
    pi1 = np.zeros_like(rho0)
    for idx, lam in enumerate(evals):
        proj = np.outer(evecs[:, idx], np.conj(evecs[:, idx]))
        if lam >= 0.0:
            pi0 = pi0 + proj
        else:
            pi1 = pi1 + proj
    return 0.5 * (_born(pi0, rho0) + _born(pi1, rho1))


# region helstrom_bound
def helstrom_bound(shots: int = 10000, seed: int = SEED) -> dict:
    """给出等先验基态与加态的 Helstrom 测量、解析成功概率和采样偏差。"""
    rho0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rho1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    delta = 0.5 * (rho0 - rho1)
    evals, evecs = np.linalg.eigh(0.5 * (delta + delta.conj().T))
    pi0 = np.zeros((2, 2), dtype=np.complex128)
    pi1 = np.zeros((2, 2), dtype=np.complex128)
    for idx, lam in enumerate(evals):
        proj = np.outer(evecs[:, idx], np.conj(evecs[:, idx]))
        if lam >= 0.0:
            pi0 = pi0 + proj
        else:
            pi1 = pi1 + proj
    analytic = 0.5 * float(np.real(np.trace(pi0 @ rho0) + np.trace(pi1 @ rho1)))
    sampled = _sample_two_state(rho0, rho1, pi0, pi1, shots, seed)
    gap = abs(sampled - analytic)
    return {"解析成功概率": analytic, "采样成功概率": sampled, "采样偏差": gap}
# endregion helstrom_bound


# region pgm_and_usd
def pgm_and_usd() -> dict:
    """计算三态 trine 的 PGM 成功概率，以及基态与加态的零误区分。"""
    angles = 2.0 * np.pi * np.arange(3) / 3.0
    states = [np.array([np.cos(a), np.sin(a)], dtype=np.complex128) for a in angles]
    rho = sum(np.outer(vec, vec.conj()) for vec in states) / 3.0
    inv_sqrt = _inv_sqrt(rho)
    pgm = 0.0
    for vec in states:
        amp = np.vdot(vec, inv_sqrt @ vec)
        pgm += (1.0 / 9.0) * float(np.real(amp * np.conj(amp)))
    zero = np.array([1.0, 0.0], dtype=np.complex128)
    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    usd, err_rate = _usd_success(zero, plus)
    return {"PGM成功概率": float(pgm), "零误成功概率": usd, "确定结果错误率": err_rate}
# endregion pgm_and_usd


def lab(num: int = 19) -> dict:
    """扫描重叠角，比较 Helstrom 与零误区分的成功概率。"""
    angles = np.linspace(0.0, 0.5 * np.pi, num)
    helstrom: list[float] = []
    usd: list[float] = []
    zero = np.array([1.0, 0.0], dtype=np.complex128)
    rho0 = np.outer(zero, zero.conj())
    for theta in angles:
        psi = np.array([np.cos(theta), np.sin(theta)], dtype=np.complex128)
        rho1 = np.outer(psi, psi.conj())
        helstrom.append(_minimum_error(rho0, rho1))
        success, _err = _usd_success(zero, psi)
        usd.append(success)
    return {"角度": [float(x) for x in angles], "Helstrom成功概率": helstrom, "零误成功概率": usd}


def demo() -> dict:
    """演示 Helstrom 区分、三态 PGM 与零误区分。"""
    report = helstrom_bound()
    report.update(pgm_and_usd())
    return report
