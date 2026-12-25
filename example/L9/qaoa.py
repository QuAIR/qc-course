# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""三比特加权最大割的 QAOA、噪声模型与一层训练。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from example.utils import adam_minimize, central_diff_grad, tc

EDGES = [(0, 1, 1.0), (1, 2, 2.0)]
MAX_CUT = 3.0
CLOUD_LAB_PARAMS = {
    1: (0.681335, 0.396261),
    2: (0.662510, 0.542849, 1.159213, 0.284103),
    3: (0.607467, 0.630309, 1.208327, 0.436821, 1.345499, 0.219370),
}
_RATIO_TOL = 5e-4
_PROB_TOL = 1e-3
_IDEAL_REF = {
    1: (0.8530, 0.640),
    2: (0.9601, 0.899),
    3: (0.9997, 0.999),
}
_NOISY_REF = {
    1: (0.8148, 0.597),
    2: (0.8935, 0.803),
    3: (0.9102, 0.863),
}


def cut_value(bitstring: str) -> float:
    """计算一个比特串在加权图上的割值。"""
    bits = [int(bit) for bit in bitstring]
    total = 0.0
    for left, right, weight in EDGES:
        if bits[left] != bits[right]:
            total += float(weight)
    return total


def approx_ratio_from_probs(probs: np.ndarray) -> float:
    """由计算基概率分布计算最大割近似比。"""
    vector = np.real(np.asarray(probs))
    expected = 0.0
    for index, prob in enumerate(vector):
        expected += float(prob) * cut_value(format(index, "03b"))
    return float(expected / MAX_CUT)


def approx_ratio_from_counts(counts: dict[str, float]) -> float:
    """由测量计数计算最大割近似比。"""
    total = float(sum(counts.values()))
    expected = 0.0
    for bitstring, count in counts.items():
        expected += cut_value(bitstring) * float(count)
    return float(expected / total / MAX_CUT)


def optimal_prob_from_probs(probs: np.ndarray) -> float:
    """返回最优割比特串 010 与 101 的概率和。"""
    vector = np.real(np.asarray(probs))
    return float(vector[0b010] + vector[0b101])


def readout_confusion(probs: np.ndarray, rate: float = 0.02) -> np.ndarray:
    """对计算基概率施加独立对称比特翻转读出噪声。"""
    vector = np.real(np.asarray(probs, dtype=np.float64))
    n_qubits = int(round(np.log2(vector.shape[0])))
    flip = np.array(
        [[1.0 - rate, rate], [rate, 1.0 - rate]],
        dtype=np.float64,
    )
    matrix = flip
    for _index in range(n_qubits - 1):
        matrix = np.kron(matrix, flip)
    return matrix @ vector


# region qaoa_circuit
def qaoa_circuit(params: Sequence[float] | np.ndarray) -> tc.Circuit:
    """构造三比特加权最大割的 QAOA 线路。"""
    circuit = tc.Circuit(3)
    for qubit in range(3):
        circuit.h(qubit)
    values = np.asarray(params, dtype=np.float64).reshape(-1, 2)
    for gamma, beta in values:
        for left, right, weight in EDGES:
            circuit.cnot(left, right)
            circuit.rz(right, theta=-float(weight) * float(gamma))
            circuit.cnot(left, right)
        for qubit in range(3):
            circuit.rx(qubit, theta=2.0 * float(beta))
    return circuit
# endregion qaoa_circuit


def _ideal_pair(params: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """返回无噪声线路的近似比和最优比特串概率。"""
    probs = np.abs(np.asarray(qaoa_circuit(params).state())) ** 2
    return approx_ratio_from_probs(probs), optimal_prob_from_probs(probs)


def _qaoa_loss(params: np.ndarray) -> float:
    """一层 QAOA 的训练损失，等于一减去近似比。"""
    ratio, _prob = _ideal_pair(params)
    return 1.0 - ratio


def _optimize_p1(start: np.ndarray) -> dict[str, Any]:
    """对一组一层参数做 Adam 训练。"""
    result = adam_minimize(
        _qaoa_loss,
        start,
        steps=60,
        lr=0.035,
        betas=(0.9, 0.999),
        eps=1e-8,
        grad_fn=lambda point: central_diff_grad(_qaoa_loss, point, h=1e-4),
    )
    return {
        "参数": np.asarray(result["x"], dtype=np.float64),
        "损失": float(result["fun"]),
    }


# region train_p1
def train_p1(seed: int = 3072) -> dict[str, Any]:
    """从三组随机初值中选出一层 QAOA 的最低损失训练结果。"""
    rng = np.random.default_rng(seed)
    inits = rng.uniform([0.05, 0.035], [1.35, 0.56], size=(3, 2))
    trained = [_optimize_p1(np.asarray(row, dtype=np.float64)) for row in inits]
    return min(trained, key=lambda item: item["损失"])
# endregion train_p1


def _two_qubit_kraus(p2: float) -> list[Any]:
    """构造两比特泡利通道的 16 个 Kraus 算符。"""
    identity = np.eye(2, dtype=np.complex128)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    pauli_y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    operators: list[Any] = []
    for left in (identity, pauli_x, pauli_y, pauli_z):
        for right in (identity, pauli_x, pauli_y, pauli_z):
            matrix = np.kron(left, right)
            if np.allclose(matrix, np.eye(4)):
                scale = np.sqrt(1.0 - p2)
            else:
                scale = np.sqrt(p2 / 15.0)
            operators.append(tc.gates.Gate((scale * matrix).reshape(2, 2, 2, 2)))
    return operators


def noisy_ratio(
    params: Sequence[float] | np.ndarray,
    p2: float = 0.01,
    readout: float = 0.02,
) -> tuple[float, float]:
    """返回双比特泡利噪声和读出翻转后的近似比与最优概率。"""
    circuit = tc.DMCircuit(3)
    for qubit in range(3):
        circuit.h(qubit)
    values = np.asarray(params, dtype=np.float64).reshape(-1, 2)
    kraus = _two_qubit_kraus(p2)
    for gamma, beta in values:
        for left, right, weight in EDGES:
            circuit.cnot(left, right)
            circuit.general_kraus(kraus, [(left, right)])
            circuit.rz(right, theta=-float(weight) * float(gamma))
            circuit.cnot(left, right)
            circuit.general_kraus(kraus, [(left, right)])
        for qubit in range(3):
            circuit.rx(qubit, theta=2.0 * float(beta))
    density = np.asarray(circuit.densitymatrix())
    probs = readout_confusion(np.real(np.diag(density)), readout)
    return approx_ratio_from_probs(probs), optimal_prob_from_probs(probs)


def to_cloud_ide_angles(gamma: float, beta: float) -> tuple[float, float, float]:
    """把一层 QAOA 参数换成云平台线路编辑器中的角度。"""
    full_turn = 2.0 * float(np.pi)
    return (
        full_turn - float(gamma),
        full_turn - 2.0 * float(gamma),
        2.0 * float(beta),
    )


def _assert_tol(got: float, target: float, tol: float, label: str) -> None:
    """断言数值偏差不超过给定容差。"""
    if abs(got - target) > tol:
        raise AssertionError(f"{label} 偏差过大")


def _depth_report() -> list[dict[str, float]]:
    """计算层数 1 到 3 的理想与噪声指标，并对照参考值。"""
    rows: list[dict[str, float]] = []
    for depth in (1, 2, 3):
        params = CLOUD_LAB_PARAMS[depth]
        ratio, prob = _ideal_pair(params)
        noisy, noisy_prob = noisy_ratio(params)
        ref_ratio, ref_prob = _IDEAL_REF[depth]
        noisy_ratio_ref, noisy_prob_ref = _NOISY_REF[depth]
        _assert_tol(ratio, ref_ratio, _RATIO_TOL, f"层数 {depth} 理想近似比")
        _assert_tol(prob, ref_prob, _PROB_TOL, f"层数 {depth} 理想最优概率")
        _assert_tol(noisy, noisy_ratio_ref, _RATIO_TOL, f"层数 {depth} 噪声近似比")
        _assert_tol(noisy_prob, noisy_prob_ref, _PROB_TOL, f"层数 {depth} 噪声最优概率")
        rows.append(
            {
                "层数": float(depth),
                "理想近似比": float(ratio),
                "理想最优概率": float(prob),
                "噪声近似比": float(noisy),
                "噪声最优概率": float(noisy_prob),
            }
        )
    return rows


def _angle_report() -> dict[str, tuple[float, float, float]]:
    """返回训练参数与初始参数对应的编辑器角度。"""
    trained = to_cloud_ide_angles(*CLOUD_LAB_PARAMS[1])
    initial = to_cloud_ide_angles(0.507133, 0.2225155)
    trained_ref = (5.601850, 4.920515, 0.792521)
    initial_ref = (5.776052, 5.268919, 0.445031)
    for got, target in zip(trained, trained_ref):
        _assert_tol(got, target, 1e-5, "训练参数编辑器角度")
    for got, target in zip(initial, initial_ref):
        _assert_tol(got, target, 1e-5, "初始参数编辑器角度")
    return {"训练角度": trained, "初始角度": initial}


def demo() -> dict[str, Any]:
    """课堂演示：评估各层理想与噪声指标，并给出编辑器角度。"""
    start_ratio, start_prob = _ideal_pair((0.507133, 0.2225155))
    _assert_tol(start_ratio, 0.7542, _RATIO_TOL, "初始近似比")
    _assert_tol(start_prob, 0.496, _PROB_TOL, "初始最优概率")
    return {
        "初始近似比": float(start_ratio),
        "初始最优概率": float(start_prob),
        "各层结果": _depth_report(),
        **_angle_report(),
    }


def lab() -> dict[str, Any]:
    """课后实验：训练一层 QAOA，并比较层数 1 到 3。"""
    trained = train_p1(3072)
    params = np.asarray(trained["参数"], dtype=np.float64)
    target = np.array(CLOUD_LAB_PARAMS[1], dtype=np.float64)
    if float(np.max(np.abs(params - target))) > 1e-5:
        raise AssertionError("训练参数偏离参考值")
    _assert_tol(float(trained["损失"]), 0.146973, 1e-5, "训练损失")
    return {
        "训练参数": params,
        "训练损失": float(trained["损失"]),
        "各层结果": _depth_report(),
    }
