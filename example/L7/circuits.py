# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第七讲门分解：CZ 构造的 CNOT、三个 CNOT 构造的 SWAP 与六个 CNOT 的 Toffoli 分解。

Toffoli 分解只用 H、CNOT 以及 T 门和它的逆，控制比特为 0 与 1，目标比特为 2。
T 门用精确对角矩阵施加，因此分解误差只来自浮点舍入。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


def _phase(circuit: tc.Circuit, qubit: int, angle: float) -> None:
    """施加精确对角相位门，矩阵为 diag(1, exp(i*angle))。"""
    gate = np.diag([1.0, np.exp(1j * angle)])
    circuit.any(qubit, unitary=gate)


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    """返回两个矩阵之差的最大绝对值。"""
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def _target_matrix(name: str) -> np.ndarray:
    """返回 CNOT、SWAP 或 Toffoli 的目标矩阵。"""
    if name == "cnot":
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=np.complex128,
        )
    if name == "swap":
        return np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=np.complex128,
        )
    if name == "toffoli":
        matrix = np.eye(8, dtype=np.complex128)
        matrix[6, 6] = 0.0
        matrix[7, 7] = 0.0
        matrix[6, 7] = 1.0
        matrix[7, 6] = 1.0
        return matrix
    raise ValueError(f"未知目标矩阵: {name}")


# region identity_circuits
def identity_circuits() -> dict[str, tc.Circuit]:
    """搭建 CZ 两侧加 H 得到的 CNOT 与三个 CNOT 组成的 SWAP。"""
    cnot = tc.Circuit(2)
    cnot.h(1)
    cnot.cz(0, 1)
    cnot.h(1)
    swap = tc.Circuit(2)
    swap.cnot(0, 1)
    swap.cnot(1, 0)
    swap.cnot(0, 1)
    return {"cnot": cnot, "swap": swap}
# endregion identity_circuits


# region toffoli_circuit
def toffoli_circuit() -> tc.Circuit:
    """搭建六个 CNOT 的 Toffoli 分解，控制比特为 0 与 1，目标比特为 2。"""
    t = np.pi / 4.0
    circuit = tc.Circuit(3)
    circuit.h(2)
    circuit.cnot(1, 2)
    _phase(circuit, 2, -t)
    circuit.cnot(0, 2)
    _phase(circuit, 2, t)
    circuit.cnot(1, 2)
    _phase(circuit, 2, -t)
    circuit.cnot(0, 2)
    _phase(circuit, 1, t)
    _phase(circuit, 2, t)
    circuit.h(2)
    circuit.cnot(0, 1)
    _phase(circuit, 0, t)
    _phase(circuit, 1, -t)
    circuit.cnot(0, 1)
    return circuit
# endregion toffoli_circuit


def gate_decompositions() -> dict[str, float]:
    """返回 CNOT、SWAP 与 Toffoli 分解相对目标矩阵的最大绝对误差。"""
    circuits = identity_circuits()
    circuits["toffoli"] = toffoli_circuit()
    errors = {}
    for name, circuit in circuits.items():
        errors[name] = _max_abs(circuit.matrix(), _target_matrix(name))
    return errors


def demo() -> dict[str, float]:
    """演示三种标准门分解相对目标矩阵的误差。"""
    errors = gate_decompositions()
    return {
        "CNOT误差": errors["cnot"],
        "SWAP误差": errors["swap"],
        "Toffoli误差": errors["toffoli"],
    }
