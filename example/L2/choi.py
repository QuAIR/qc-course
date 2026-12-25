# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""Choi 矩阵。

未归一化 Choi 算符 J 等于 sum_{i,j} |i><j| kron N(|i><j|)，
也等于信道作用在 2 倍 |Phi+><Phi+| 上得到的算符。
对输出系统求偏迹后，保迹信道满足结果为单位矩阵，完全正信道的 J 半正定。

归一化 Choi 态取 J 的一半，即信道作用在 |Phi+><Phi+| 上的结果。
转置映射的归一化 Choi 态最小本征值为 -0.5。
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from example.utils import tc


def amplitude_damping_map(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    """返回把振幅阻尼作用到 2 乘 2 算符的函数。"""

    def apply(rho: np.ndarray) -> np.ndarray:
        """把振幅阻尼作用到单个算符。"""
        dmc = tc.DMCircuit(1, dminputs=np.asarray(rho, dtype=np.complex128))
        dmc.general_kraus(tc.channels.amplitudedampingchannel(float(gamma), p=1.0), 0)
        return np.asarray(dmc.densitymatrix(), dtype=np.complex128)

    return apply


def transpose_map(rho: np.ndarray) -> np.ndarray:
    """计算转置映射，输出为输入矩阵的转置。"""
    return np.transpose(np.asarray(rho, dtype=np.complex128))


def trace_output(operator: np.ndarray) -> np.ndarray:
    """对第二个量子比特求偏迹，不把结果归一化到迹为一。"""
    reduced = tc.quantum.reduced_density_matrix(operator, cut=[1], normalize=False)
    return np.asarray(reduced, dtype=np.complex128)


def choi_operator_from_circuit(gamma: float = 0.3) -> np.ndarray:
    """在两比特密度矩阵线路上对 2 倍 |Phi+><Phi+| 施加振幅阻尼。"""
    phi = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    seed = 2.0 * np.outer(phi, np.conjugate(phi))
    dmc = tc.DMCircuit(2, dminputs=seed)
    dmc.general_kraus(tc.channels.amplitudedampingchannel(float(gamma), p=1.0), 1)
    return np.asarray(dmc.densitymatrix(), dtype=np.complex128)


# region choi_matrix
def choi_matrix(
    map_fn: Callable[[np.ndarray], np.ndarray], normalized: bool = False
) -> np.ndarray:
    """构造未归一化 Choi 算符，normalized 为真时返回该算符的一半。"""
    acc = np.zeros((4, 4), dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            op = np.zeros((2, 2), dtype=np.complex128)
            op[i, j] = 1.0
            acc = acc + np.kron(op, np.asarray(map_fn(op), dtype=np.complex128))
    if normalized:
        acc = acc / 2.0
    return acc
# endregion choi_matrix


def demo() -> dict:
    """返回振幅阻尼 Choi 算符与转置映射的本征值诊断。"""
    gamma = 0.3
    operator = choi_operator_from_circuit(gamma)
    via_map = choi_matrix(amplitude_damping_map(gamma), normalized=False)
    herm = 0.5 * (operator + operator.conj().T)
    transposed = choi_matrix(transpose_map, normalized=True)
    trans_herm = 0.5 * (transposed + transposed.conj().T)
    return {
        "最小本征值": float(np.min(np.real(np.linalg.eigvalsh(herm)))),
        "偏迹误差": float(np.linalg.norm(trace_output(operator) - np.eye(2))),
        "两种构造误差": float(np.linalg.norm(operator - via_map)),
        "转置最小本征值": float(np.min(np.real(np.linalg.eigvalsh(trans_herm)))),
    }
