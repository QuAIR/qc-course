# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""CNOT 存储器超信道的 Choi 矩阵与链乘积。"""

from __future__ import annotations

import numpy as np

from example.utils import tc


def amplitude_damping_kraus(gamma: float) -> list[np.ndarray]:
    """返回标准振幅阻尼信道的两个 Kraus 算符。"""
    keep = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
    jump = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    return [keep, jump]


def channel_choi(kraus: list[np.ndarray]) -> np.ndarray:
    """用参考比特上的最大纠缠态计算单比特信道的 Choi 矩阵。"""
    circuit = tc.DMCircuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.general_kraus(kraus, 1)
    return 2.0 * np.asarray(circuit.densitymatrix(), dtype=np.complex128)


def comb_choi() -> np.ndarray:
    """返回 CNOT 存储器超信道在四比特空间上的 Choi 算符。"""
    branch0 = np.zeros(16, dtype=np.complex128)
    branch1 = np.zeros(16, dtype=np.complex128)
    branch0[0] = 1.0
    branch0[15] = 1.0
    branch1[3] = 1.0
    branch1[12] = 1.0
    return np.outer(branch0, branch0.conj()) + np.outer(branch1, branch1.conj())


def trace_output(choi: np.ndarray) -> np.ndarray:
    """对 Choi 矩阵的输出比特求偏迹，保留参考比特。"""
    tensor = np.asarray(choi, dtype=np.complex128).reshape(2, 2, 2, 2)
    return np.einsum("abcb->ac", tensor)


# region superchannel_choi
def superchannel_choi(kraus: list[np.ndarray]) -> np.ndarray:
    """用 CNOT 存储器的前后处理电路计算输出信道的 Choi 矩阵。"""
    circuit = tc.DMCircuit(3)
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.cnot(1, 2)
    circuit.general_kraus(kraus, 1)
    circuit.cnot(1, 2)
    reduced = tc.quantum.reduced_density_matrix(circuit.densitymatrix(), cut=[2])
    return 2.0 * np.asarray(reduced, dtype=np.complex128)
# endregion superchannel_choi


# region link_product
def link_product(c_theta: np.ndarray, j_channel: np.ndarray) -> np.ndarray:
    """用链乘积收缩超信道 Choi 算符与输入信道 Choi 矩阵。"""
    eye = np.eye(2, dtype=np.complex128)
    middle = np.kron(np.kron(eye, np.asarray(j_channel, dtype=np.complex128).T), eye)
    merged = np.asarray(c_theta, dtype=np.complex128) @ middle
    tensor = merged.reshape([2] * 8)
    tensor = np.transpose(tensor, axes=[1, 2, 0, 3, 5, 6, 4, 7])
    tensor = tensor.reshape(4, 4, 4, 4)
    traced = np.trace(tensor, axis1=0, axis2=2)
    return np.asarray(traced, dtype=np.complex128)
# endregion link_product


def compare_channel(kraus: list[np.ndarray]) -> dict:
    """比较电路 Choi 矩阵与链乘积，并给出厄米性、正定性与保迹误差。"""
    produced = superchannel_choi(kraus)
    linked = link_product(comb_choi(), channel_choi(kraus))
    herm = 0.5 * (produced + produced.conj().T)
    min_eig = float(np.min(np.linalg.eigvalsh(herm)))
    trace_err = float(np.max(np.abs(trace_output(produced) - np.eye(2))))
    link_err = float(np.max(np.abs(produced - linked)))
    return {
        "最小本征值": min_eig,
        "保迹误差": trace_err,
        "链乘积误差": link_err,
        "厄米误差": float(np.max(np.abs(produced - produced.conj().T))),
    }


def demo() -> dict:
    """演示恒等信道被超信道保持，并核对振幅阻尼的 Choi 矩阵。"""
    identity = [np.eye(2, dtype=np.complex128)]
    identity_out = superchannel_choi(identity)
    identity_ref = channel_choi(identity)
    damping = compare_channel(amplitude_damping_kraus(0.3))
    return {
        "恒等误差": float(np.max(np.abs(identity_out - identity_ref))),
        "最小本征值": damping["最小本征值"],
        "保迹误差": damping["保迹误差"],
        "链乘积误差": damping["链乘积误差"],
    }
