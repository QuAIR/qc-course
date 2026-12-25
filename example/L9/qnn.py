# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""单比特数据重上传量子神经网络及其均方误差梯度。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from example.utils import central_diff_grad, parameter_shift_grad, tc

_X_VALUES: np.ndarray | None = None
_Y_VALUES: np.ndarray | None = None


def _targets() -> tuple[np.ndarray, np.ndarray]:
    """返回十个训练点及目标函数值。"""
    global _X_VALUES, _Y_VALUES
    if _X_VALUES is None or _Y_VALUES is None:
        x_values = np.linspace(-np.pi, np.pi, 10)
        y_values = 0.5 * np.sin(2.0 * x_values) + 0.3 * np.cos(x_values)
        _X_VALUES = x_values
        _Y_VALUES = y_values
    return _X_VALUES, _Y_VALUES


def _apply_rz(state: np.ndarray, angle: float) -> np.ndarray:
    """对单比特态作用 RZ。"""
    phase = np.exp(-0.5j * float(angle))
    out = state.copy()
    out[0] = phase * state[0]
    out[1] = np.conjugate(phase) * state[1]
    return out


def _apply_ry(state: np.ndarray, angle: float) -> np.ndarray:
    """对单比特态作用 RY。"""
    cos = np.cos(0.5 * float(angle))
    sin = np.sin(0.5 * float(angle))
    amp0 = state[0]
    amp1 = state[1]
    return np.array(
        [cos * amp0 - sin * amp1, sin * amp0 + cos * amp1],
        dtype=np.complex128,
    )


def _apply_rot(state: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """按 RZ、RY、RZ 的顺序作用一个旋转块。"""
    state = _apply_rz(state, float(angles[0]))
    state = _apply_ry(state, float(angles[1]))
    return _apply_rz(state, float(angles[2]))


# region reuploading_circuit
def reuploading_circuit(params: np.ndarray, x_value: float) -> tc.Circuit:
    """用 TensorCircuit 构造单比特三层数据重上传线路。"""
    blocks = np.asarray(params, dtype=np.float64).reshape(3, 3)
    circuit = tc.Circuit(1)
    for idx, block in enumerate(blocks):
        if idx > 0:
            circuit.rz(0, theta=float(x_value))
        circuit.rz(0, theta=float(block[0]))
        circuit.ry(0, theta=float(block[1]))
        circuit.rz(0, theta=float(block[2]))
    return circuit
# endregion reuploading_circuit


# region reuploading_qnn
def reuploading_qnn(params: np.ndarray, x_value: float) -> float:
    """单比特数据重上传网络在输入 x_value 上的 Z 期望。"""
    blocks = np.asarray(params, dtype=np.float64).reshape(3, 3)
    state = np.array([1.0, 0.0], dtype=np.complex128)
    state = _apply_rot(state, blocks[0])
    state = _apply_rot(_apply_rz(state, float(x_value)), blocks[1])
    state = _apply_rot(_apply_rz(state, float(x_value)), blocks[2])
    return float(np.abs(state[0]) ** 2 - np.abs(state[1]) ** 2)
# endregion reuploading_qnn


def _mse_loss(params: np.ndarray) -> float:
    """计算重上传网络在训练集上的均方误差。"""
    x_values, y_values = _targets()
    prediction = np.array([reuploading_qnn(params, float(x_value)) for x_value in x_values])
    residual = prediction - y_values
    return float(np.mean(residual * residual))


def mse_parameter_shift_grad(params: np.ndarray) -> np.ndarray:
    """用期望的参数移位和链式法则计算均方误差梯度。"""
    x_values, y_values = _targets()
    point = np.asarray(params, dtype=np.float64)
    prediction = np.array([reuploading_qnn(point, float(x_value)) for x_value in x_values])
    residual = prediction - y_values
    gradient = np.zeros_like(point)
    count = float(len(x_values))
    for index, x_value in enumerate(x_values):
        partial = parameter_shift_grad(
            lambda current, xx=float(x_value): reuploading_qnn(current, xx),
            point,
        )
        gradient = gradient + float(residual[index]) * partial
    return (2.0 / count) * gradient


def _fit_from(start: np.ndarray, maxiter: int) -> float:
    """从给定初值出发用 L-BFGS-B 拟合目标函数。"""
    result = minimize(
        _mse_loss,
        np.asarray(start, dtype=np.float64),
        method="L-BFGS-B",
        jac=mse_parameter_shift_grad,
        options={"maxiter": maxiter},
    )
    return float(result.fun)


def _seed_start(seed: int) -> np.ndarray:
    """用正态分布生成九个训练参数。"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=9)


def demo() -> dict[str, float]:
    """课堂演示：校验均方误差梯度，并做 25 步拟合。"""
    start = _seed_start(100)
    analytic = mse_parameter_shift_grad(start)
    numeric = central_diff_grad(_mse_loss, start)
    grad_error = float(np.max(np.abs(analytic - numeric)))
    assert grad_error < 1e-6, "均方误差梯度与中心差分不一致"
    loss = _fit_from(start, 25)
    return {"梯度误差": grad_error, "演示损失": loss}


def lab() -> dict[str, float]:
    """课后实验：在三个种子上训练并检查最佳均方误差。"""
    losses = [_fit_from(_seed_start(seed), 100) for seed in (100, 101, 102)]
    best = float(min(losses))
    assert best < 1e-4, "最佳均方误差未达到要求"
    return {
        "最佳损失": best,
        "种子100损失": float(losses[0]),
        "种子101损失": float(losses[1]),
        "种子102损失": float(losses[2]),
    }
