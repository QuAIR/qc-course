# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""开边界横场 Ising 模型上的硬件高效变分量子本征求解器。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from example.models import ground_energy, tfim_matrix
from example.utils import parameter_shift_grad, tc

_N = 4
_HAMILTONIAN: np.ndarray | None = None
_RY_INDEX: list[tuple[np.ndarray, np.ndarray]] | None = None
_CNOT_INDEX: list[tuple[np.ndarray, np.ndarray]] | None = None


def _hamiltonian() -> np.ndarray:
    """返回缓存的四比特横场 Ising 哈密顿量。"""
    global _HAMILTONIAN
    if _HAMILTONIAN is None:
        _HAMILTONIAN = np.asarray(tfim_matrix(_N, 1.0, 1.0))
    return _HAMILTONIAN


def _layouts() -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """构造单比特旋转与 CNOT 使用的振幅下标。"""
    global _RY_INDEX, _CNOT_INDEX
    if _RY_INDEX is None or _CNOT_INDEX is None:
        dimension = 1 << _N
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for qubit in range(_N):
            shift = _N - 1 - qubit
            step = 1 << shift
            low = np.array(
                [index for index in range(dimension) if ((index >> shift) & 1) == 0],
                dtype=np.int64,
            )
            pairs.append((low, low + step))
        cnots: list[tuple[np.ndarray, np.ndarray]] = []
        for qubit in range(_N - 1):
            control = _N - 1 - qubit
            target = _N - 1 - (qubit + 1)
            left = np.array(
                [
                    index
                    for index in range(dimension)
                    if ((index >> control) & 1) == 1 and ((index >> target) & 1) == 0
                ],
                dtype=np.int64,
            )
            cnots.append((left, left ^ (1 << target)))
        _RY_INDEX = pairs
        _CNOT_INDEX = cnots
    return _RY_INDEX, _CNOT_INDEX


def _apply_ry(state: np.ndarray, qubit: int, angle: float) -> None:
    """在指定比特上原地作用 RY 门。"""
    pairs, _cnots = _layouts()
    low, high = pairs[qubit]
    cos = np.cos(0.5 * angle)
    sin = np.sin(0.5 * angle)
    amp0 = state[low].copy()
    amp1 = state[high].copy()
    state[low] = cos * amp0 - sin * amp1
    state[high] = sin * amp0 + cos * amp1


def _apply_cnot(state: np.ndarray, control: int) -> None:
    """在相邻比特上原地作用 CNOT，控制比特为 control。"""
    _pairs, cnots = _layouts()
    left, right = cnots[control]
    saved = state[left].copy()
    state[left] = state[right]
    state[right] = saved


def _ansatz_state(params: np.ndarray) -> np.ndarray:
    """制备硬件高效拟设态：首层 RY，其后每层为 CNOT 链加 RY。"""
    theta = np.asarray(params, dtype=np.float64).reshape(-1, _N)
    state = np.zeros(1 << _N, dtype=np.complex128)
    state[0] = 1.0
    for qubit in range(_N):
        _apply_ry(state, qubit, float(theta[0, qubit]))
    for layer in theta[1:]:
        for qubit in range(_N - 1):
            _apply_cnot(state, qubit)
        for qubit in range(_N):
            _apply_ry(state, qubit, float(layer[qubit]))
    return state


# region vqe_ansatz_circuit
def vqe_ansatz_circuit(params: np.ndarray) -> tc.Circuit:
    """用 TensorCircuit 构造硬件高效拟设：首层 RY，其后每层 CNOT 链加 RY。"""
    theta = np.asarray(params, dtype=np.float64).reshape(-1, _N)
    circuit = tc.Circuit(_N)
    for qubit in range(_N):
        circuit.ry(qubit, theta=float(theta[0, qubit]))
    for layer in theta[1:]:
        for qubit in range(_N - 1):
            circuit.cnot(qubit, qubit + 1)
        for qubit in range(_N):
            circuit.ry(qubit, theta=float(layer[qubit]))
    return circuit
# endregion vqe_ansatz_circuit


# region vqe_ansatz_energy
def vqe_ansatz_energy(params: np.ndarray) -> float:
    """计算硬件高效拟设在开边界横场 Ising 模型上的能量。"""
    state = _ansatz_state(np.asarray(params, dtype=np.float64))
    return float(np.real(np.vdot(state, _hamiltonian() @ state)))
# endregion vqe_ansatz_energy


def _initial_params(layers: int, seed: int) -> np.ndarray:
    """按种子生成变分参数，取值范围为零到圆周率。"""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, np.pi, size=(layers + 1) * _N)


def _optimize(layers: int, seed: int, maxiter: int) -> dict[str, float]:
    """用参数移位梯度的 L-BFGS-B 最小化拟设能量。"""
    start = _initial_params(layers, seed)
    initial = float(vqe_ansatz_energy(start))
    result = minimize(
        vqe_ansatz_energy,
        start,
        method="L-BFGS-B",
        jac=lambda point: parameter_shift_grad(vqe_ansatz_energy, point),
        options={"maxiter": maxiter},
    )
    final = float(result.fun)
    return {
        "初始能量": initial,
        "最终能量": final,
        "基态能量": float(ground_energy(_N, 1.0, 1.0)),
        "层数": float(layers),
        "迭代上限": float(maxiter),
    }


def demo() -> dict[str, float]:
    """课堂演示：三层拟设做 20 步优化，能量应下降。"""
    report = _optimize(layers=3, seed=2026, maxiter=20)
    assert report["最终能量"] < report["初始能量"], "变分优化未能降低能量"
    return report


def lab() -> dict[str, float]:
    """课后实验：三层拟设做 200 步优化，能量应接近基态。"""
    report = _optimize(layers=3, seed=2026, maxiter=200)
    gap = abs(report["最终能量"] - report["基态能量"])
    assert gap < 1e-3, "最终能量未接近基态"
    report["能量误差"] = float(gap)
    return report
