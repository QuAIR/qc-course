# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""L9 与 L10 共用的开边界一维横场 Ising 模型（TFIM）与泡利串矩阵。"""

from __future__ import annotations

import numpy as np

PAULI_I = np.eye(2, dtype=np.complex128)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = {"X": PAULI_X, "Y": PAULI_Y, "Z": PAULI_Z}


# region tfim_terms
def tfim_terms(
    n: int = 4,
    J: float = 1.0,
    h: float = 1.0,
) -> list[tuple[float, str, tuple[int, ...]]]:
    """返回开边界横场 Ising 模型的泡利项列表（系数、类型、作用比特）。"""
    terms: list[tuple[float, str, tuple[int, ...]]] = []
    for i in range(n - 1):
        terms.append((-float(J), "ZZ", (i, i + 1)))
    for i in range(n):
        terms.append((-float(h), "X", (i,)))
    return terms
# endregion tfim_terms


def term_matrix(n: int, kind: str, sites: tuple[int, ...]) -> np.ndarray:
    """构造泡利串在 n 比特全空间上的矩阵，kind 的第 k 个字母作用在 sites 的第 k 个比特上。"""
    if len(kind) != len(sites) or any(letter not in PAULIS for letter in kind):
        raise ValueError(f"不支持的泡利项类型: {kind}")
    ops = [PAULI_I] * n
    for letter, site in zip(kind, sites):
        ops[site] = PAULIS[letter]
    mat = ops[0]
    for op in ops[1:]:
        mat = np.kron(mat, op)
    return mat


def tfim_matrix(n: int = 4, J: float = 1.0, h: float = 1.0) -> np.ndarray:
    """构造开边界横场 Ising 模型哈密顿量矩阵。"""
    dim = 1 << n
    ham = np.zeros((dim, dim), dtype=np.complex128)
    for coeff, kind, sites in tfim_terms(n=n, J=J, h=h):
        ham = ham + coeff * term_matrix(n, kind, sites)
    return ham


def ground_energy(n: int = 4, J: float = 1.0, h: float = 1.0) -> float:
    """求开边界横场 Ising 模型的精确基态能量。"""
    eigvals = np.linalg.eigvalsh(tfim_matrix(n=n, J=J, h=h))
    return float(eigvals[0])
