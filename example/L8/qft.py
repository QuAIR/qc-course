# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第八讲量子傅里叶变换。

比特 0 是最高有效位。受控旋转 R_k 的矩阵是 diag(1, exp(2*pi*i/2^k))，
线路末尾用交换门把比特顺序还原，使线路矩阵等于 DFT_N[k, j] = exp(2*pi*i*j*k/2^n)/sqrt(2^n)。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


def dft_matrix(n: int) -> np.ndarray:
    """返回最高有效位约定下的离散傅里叶变换矩阵。"""
    dim = 1 << n
    indices = np.arange(dim)
    phase = np.exp(2j * np.pi * indices.reshape(-1, 1) * indices / dim)
    return phase / np.sqrt(dim)


# region qft_circuit
def qft_circuit(n: int, max_k: int | None = None) -> tc.Circuit:
    """构建最高有效位在前的量子傅里叶变换，可截断受控旋转。"""
    circuit = tc.Circuit(n)
    for target in range(n):
        circuit.h(target)
        for control in range(target + 1, n):
            order = control - target + 1
            if max_k is not None and order > max_k:
                continue
            alpha = 2.0 * np.pi / float(2**order)
            phase = np.diag([1.0, 1.0, 1.0, np.exp(1j * alpha)])
            circuit.any(control, target, unitary=phase)
    for left in range(n // 2):
        circuit.swap(left, n - 1 - left)
    return circuit
# endregion qft_circuit


def aqft_circuit(n: int, max_k: int) -> tc.Circuit:
    """构建只保留 k 不超过 max_k 的受控旋转的近似量子傅里叶变换。"""
    if max_k < 1 or max_k > n:
        raise ValueError("截断阶数必须介于1与比特数之间")
    return qft_circuit(n, max_k=max_k)


def apply_inverse_qft(circuit: tc.Circuit, n: int) -> None:
    """在已有线路的前 n 个量子比特上施加逆量子傅里叶变换。"""
    unitary = np.asarray(qft_circuit(n).matrix(), dtype=np.complex128)
    circuit.any(*range(n), unitary=unitary.conj().T)


def transformation_error(n: int) -> float:
    """返回 QFT 线路矩阵与离散傅里叶变换矩阵的最大绝对误差。"""
    got = np.asarray(qft_circuit(n).matrix(), dtype=np.complex128)
    return float(np.max(np.abs(got - dft_matrix(n))))


def approximation_fidelities(n: int = 4) -> list[float]:
    """返回截断阶从 1 到 n 的过程保真度 |Tr(U^dagger V)|^2/4^n。"""
    exact = np.asarray(qft_circuit(n).matrix(), dtype=np.complex128)
    scale = float(exact.shape[0] ** 2)
    values: list[float] = []
    for level in range(1, n + 1):
        approx = np.asarray(aqft_circuit(n, level).matrix(), dtype=np.complex128)
        overlap = np.trace(exact.conj().T @ approx)
        values.append(float(abs(overlap) ** 2 / scale))
    return values


def demo() -> dict[str, float | list[float]]:
    """演示 3、4 比特 QFT 误差与 4 比特近似 QFT 保真度。"""
    return {
        "三比特误差": transformation_error(3),
        "四比特误差": transformation_error(4),
        "近似保真度": approximation_fidelities(4),
    }
