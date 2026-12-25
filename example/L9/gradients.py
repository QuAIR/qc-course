# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""单比特 RY 期望的参数移位梯度与中心差分校验。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from example.utils import central_diff_grad, parameter_shift_grad, tc


def _z_expectation(params: np.ndarray) -> float:
    """返回单比特 RY 旋转后的 Z 期望。"""
    circuit = tc.Circuit(1)
    circuit.ry(0, theta=float(params[0]))
    return float(np.real(circuit.expectation_ps(z=[0])))


# region single_qubit_grad_check
def single_qubit_grad_check(
    angles: Sequence[float] | None = None,
) -> dict[str, float]:
    """比较单比特 RY 期望的参数移位梯度、中心差分和解析导数。"""
    if angles is None:
        angles = (0.3, 0.8, 1.2, float(np.pi) / 2.0, 2.2)
    shift_error = 0.0
    diff_error = 0.0
    for theta in angles:
        point = np.array([float(theta)], dtype=np.float64)
        exact = -float(np.sin(point[0]))
        shift = float(parameter_shift_grad(_z_expectation, point)[0])
        diff = float(central_diff_grad(_z_expectation, point)[0])
        shift_error = max(shift_error, abs(shift - exact))
        diff_error = max(diff_error, abs(diff - exact))
    return {"参数移位误差": shift_error, "中心差分误差": diff_error}
# endregion single_qubit_grad_check


def demo() -> dict[str, float]:
    """课堂演示：检查参数移位与中心差分是否达到精度要求。"""
    report = single_qubit_grad_check()
    assert report["参数移位误差"] < 1e-12, "参数移位误差过大"
    assert report["中心差分误差"] < 1e-8, "中心差分误差过大"
    return report


def lab() -> dict[str, float]:
    """课后实验：重复单比特梯度精度检查。"""
    return demo()
