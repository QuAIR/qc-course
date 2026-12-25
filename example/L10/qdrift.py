# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""开边界横场 Ising 模型的 qDRIFT 信道、抽样与 Trotter 比较，以及长尾模型上的对照。"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.linalg import expm

from example.L10.trotter import trotter_circuit
from example.models import term_matrix, tfim_terms
from example.utils import tc

Terms = list[tuple[float, str, tuple[int, ...]]]

lambda_val = 7.0
_REFERENCE = {
    8: 0.909,
    16: 0.809,
    32: 0.610,
    64: 0.392,
    128: 0.225,
}
_PAULIS: list[tuple[float, np.ndarray]] | None = None
_EXACT: np.ndarray | None = None


def _pauli_operators(terms: Terms | None = None) -> list[tuple[float, np.ndarray]]:
    """返回各项的系数和泡利矩阵，默认取横场 Ising 模型。"""
    global _PAULIS
    if terms is not None:
        return [(float(coeff), term_matrix(4, kind, sites)) for coeff, kind, sites in terms]
    if _PAULIS is None:
        _PAULIS = [
            (float(coeff), term_matrix(4, kind, sites))
            for coeff, kind, sites in tfim_terms(4, 1.0, 1.0)
        ]
    return _PAULIS


def _step_unitaries(
    tau: float,
    terms: Terms | None = None,
) -> list[tuple[float, np.ndarray]]:
    """构造单步 qDRIFT 的抽样概率和对应幺正。"""
    operators = _pauli_operators(terms)
    total_weight = sum(abs(coeff) for coeff, _ in operators)
    packed: list[tuple[float, np.ndarray]] = []
    for coeff, pauli in operators:
        sign = float(np.sign(coeff))
        unitary = expm(-1j * float(tau) * sign * pauli)
        packed.append((abs(coeff) / total_weight, unitary))
    return packed


def _mix_unitaries(
    rho: np.ndarray,
    packed: list[tuple[float, np.ndarray]],
) -> np.ndarray:
    """对密度矩阵施加预先算好的 qDRIFT 混合。"""
    acc = np.zeros_like(rho)
    for prob, unitary in packed:
        acc = acc + prob * (unitary @ rho @ unitary.conj().T)
    return acc


def _apply_drift_gate(circuit: tc.Circuit, term: tuple[Any, ...], tau: float) -> None:
    """向线路追加一个带符号的 qDRIFT 演化门。"""
    coeff, kind, sites = term
    theta = 2.0 * float(tau) * float(np.sign(float(coeff)))
    if kind == "X":
        circuit.rx(sites[0], theta=theta)
    elif kind == "ZZ":
        circuit.rzz(sites[0], sites[1], theta=theta)
    else:
        raise ValueError("不支持的泡利项类型")


# region qdrift_sample_circuit
def qdrift_sample_circuit(
    n_gates: int,
    rng: np.random.Generator,
    t: float = 1.0,
) -> np.ndarray:
    """采样一条 qDRIFT 随机乘积线路并返回末态。"""
    tau = lambda_val * float(t) / float(n_gates)
    circuit = tc.Circuit(4)
    terms = tfim_terms(4, 1.0, 1.0)
    weights = np.array([abs(float(item[0])) for item in terms], dtype=np.float64)
    picked = rng.choice(len(terms), size=int(n_gates), p=weights / np.sum(weights))
    for index in picked:
        _apply_drift_gate(circuit, terms[int(index)], tau)
    return np.asarray(circuit.state())
# endregion qdrift_sample_circuit


# region qdrift_exact_channel
def qdrift_exact_channel(
    n_steps: int,
    t: float = 1.0,
    terms: Terms | None = None,
) -> np.ndarray:
    """迭代精确单步 qDRIFT 信道，初态为全零计算基，默认取横场 Ising 模型。"""
    total_weight = sum(abs(coeff) for coeff, _ in _pauli_operators(terms))
    tau = total_weight * float(t) / float(n_steps)
    unitaries = _step_unitaries(tau, terms)
    rho = np.zeros((16, 16), dtype=np.complex128)
    rho[0, 0] = 1.0
    for _step in range(int(n_steps)):
        rho = _mix_unitaries(rho, unitaries)
    return rho
# endregion qdrift_exact_channel


def exact_density(t: float = 1.0, terms: Terms | None = None) -> np.ndarray:
    """返回从全零计算基出发精确演化后的纯态密度矩阵，默认取横场 Ising 模型。"""
    global _EXACT
    cacheable = terms is None and float(t) == 1.0
    if cacheable and _EXACT is not None:
        return _EXACT
    ham = sum(coeff * pauli for coeff, pauli in _pauli_operators(terms))
    state = expm(-1j * float(t) * ham)[:, 0]
    density = np.outer(state, np.conjugate(state))
    if cacheable:
        _EXACT = density
    return density


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """计算两个密度矩阵的迹距离。"""
    return 0.5 * float(np.linalg.norm(rho - sigma, ord="nuc"))


def monte_carlo_density(
    n_steps: int,
    trajectories: int,
    seed: int,
    t: float = 1.0,
) -> np.ndarray:
    """对 qDRIFT 随机线路系综做等权平均。"""
    rng = np.random.default_rng(seed)
    rho = np.zeros((16, 16), dtype=np.complex128)
    for _index in range(int(trajectories)):
        state = qdrift_sample_circuit(int(n_steps), rng, t)
        rho = rho + np.outer(state, np.conjugate(state))
    return rho / float(trajectories)


def _trotter_density(steps: int) -> np.ndarray:
    """返回一阶 Trotter 演化后的纯态密度矩阵。"""
    state = np.asarray(trotter_circuit(1, steps, 1.0).state())
    return np.outer(state, np.conjugate(state))


def _product_formula_density(steps: int, terms: Terms, t: float = 1.0) -> np.ndarray:
    """按项的顺序做 steps 步一阶乘积公式，返回从全零计算基出发的末态密度矩阵。"""
    step = np.eye(16, dtype=np.complex128)
    for coeff, pauli in _pauli_operators(terms):
        step = expm(-1j * float(t) / float(steps) * coeff * pauli) @ step
    state = np.linalg.matrix_power(step, int(steps))[:, 0]
    return np.outer(state, np.conjugate(state))


def _channel_distance(n_steps: int, exact: np.ndarray) -> float:
    """计算精确 qDRIFT 信道到精确演化态的迹距离。"""
    return trace_distance(qdrift_exact_channel(n_steps), exact)


def _check_reference(distances: dict[int, float]) -> None:
    """对照各步数的参考迹距离。"""
    for n_steps, target in _REFERENCE.items():
        got = distances[n_steps]
        if abs(got - target) / target > 2e-2:
            raise AssertionError("qDRIFT 迹距离偏离参考值")


def long_tail_terms() -> Terms:
    """返回长尾模型：四比特上作用于一或两个比特的全部 66 个泡利串，X0X1 的系数为 1，其余都是 1/66。"""
    strings = [
        ("".join(kind), sites)
        for weight in (1, 2)
        for sites in itertools.combinations(range(4), weight)
        for kind in itertools.product("XYZ", repeat=weight)
    ]
    head = ("XX", (0, 1))
    small = 1.0 / float(len(strings))
    tail = [(small, kind, sites) for kind, sites in strings if (kind, sites) != head]
    return [(1.0, *head)] + tail


def long_tail_comparison(t: float = 1.0) -> list[dict[str, Any]]:
    """长尾模型上门数相同时，qDRIFT 精确信道与一阶 Trotter 到精确末态的迹距离。"""
    terms = long_tail_terms()
    exact = exact_density(t, terms)
    rows = []
    for steps in (1, 2, 4, 8):
        n_gates = steps * len(terms)
        channel = qdrift_exact_channel(n_gates, t, terms)
        product = _product_formula_density(steps, terms, t)
        rows.append(
            {
                "门数": n_gates,
                "qDRIFT信道迹距离": trace_distance(channel, exact),
                "Trotter步数": steps,
                "Trotter迹距离": trace_distance(product, exact),
            }
        )
    return rows


def demo() -> dict[str, Any]:
    """课堂演示：比较步数 16 和 64 的信道与 20 条抽样。"""
    exact = exact_density()
    rows = []
    for n_steps in (16, 64):
        channel = _channel_distance(n_steps, exact)
        ensemble = monte_carlo_density(n_steps, 20, 7)
        rows.append(
            {
                "步数": n_steps,
                "信道迹距离": channel,
                "蒙特卡洛迹距离": trace_distance(ensemble, exact),
            }
        )
    return {"抽样条数": 20, "结果": rows}


def lab() -> dict[str, Any]:
    """课后实验：完整步数表、50 条抽样、与一阶 Trotter 的比较，以及长尾模型上的对照。"""
    exact = exact_density()
    steps = (8, 16, 32, 64, 128)
    channel_distances = {n_steps: _channel_distance(n_steps, exact) for n_steps in steps}
    _check_reference(channel_distances)
    rows = []
    for n_steps in steps:
        ensemble = monte_carlo_density(n_steps, 50, 7)
        channel_rho = qdrift_exact_channel(n_steps)
        mc_to_exact = trace_distance(ensemble, exact)
        channel_to_exact = channel_distances[n_steps]
        ensemble_gap = abs(mc_to_exact - channel_to_exact)
        ensemble_to_channel = trace_distance(ensemble, channel_rho)
        trotter_steps = n_steps // 7
        trotter_to_exact = trace_distance(_trotter_density(trotter_steps), exact)
        if n_steps >= 32:
            assert ensemble_gap < 0.08, "蒙特卡洛迹距离与信道迹距离相差过大"
            assert ensemble_to_channel < 0.25, "蒙特卡洛系综远离精确信道"
        if n_steps >= 16:
            assert trotter_to_exact < channel_to_exact, "一阶 Trotter 未优于 qDRIFT"
        rows.append(
            {
                "步数": n_steps,
                "信道迹距离": channel_to_exact,
                "蒙特卡洛迹距离": mc_to_exact,
                "迹距离差": ensemble_gap,
                "系综到信道": ensemble_to_channel,
                "Trotter步数": trotter_steps,
                "Trotter迹距离": trotter_to_exact,
            }
        )
    long_tail = long_tail_comparison()
    for row in long_tail:
        assert row["qDRIFT信道迹距离"] < row["Trotter迹距离"], "长尾模型上 qDRIFT 未优于一阶 Trotter"
    return {"抽样条数": 50, "结果": rows, "长尾模型": long_tail}
