# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""开边界横场 Ising 模型的一阶与二阶 Trotter 线路。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from example.models import tfim_matrix, tfim_terms
from example.utils import tc

_STEPS = (1, 2, 4, 8, 16, 32)
_ORDER1_REF = (1.85, 0.773, 0.356, 0.174, 0.0865, 0.0432)
_ORDER2_REF = (1.39, 0.291, 0.0665, 0.0162, 0.00404, 0.00101)


def _apply_term(
    circuit: tc.Circuit,
    coeff: float,
    kind: str,
    sites: tuple[int, ...],
    dt: float,
) -> None:
    """把单个泡利项的时间演化门追加到线路。"""
    theta = 2.0 * float(coeff) * float(dt)
    if kind == "ZZ":
        circuit.rzz(sites[0], sites[1], theta=theta)
    elif kind == "X":
        circuit.rx(sites[0], theta=theta)
    else:
        raise ValueError("不支持的泡利项类型")


# region trotter_circuit
def trotter_circuit(order: int, steps: int, t: float = 1.0) -> tc.Circuit:
    """构造开边界横场 Ising 模型的一阶或二阶 Trotter 线路。"""
    circuit = tc.Circuit(4)
    dt = float(t) / float(steps)
    terms = tfim_terms(4, 1.0, 1.0)
    backward = tuple(reversed(terms))
    groups = (backward,) if int(order) == 1 else (backward, terms)
    scale = 1.0 if int(order) == 1 else 0.5
    for _step in range(int(steps)):
        for group in groups:
            for coeff, kind, sites in group:
                _apply_term(circuit, coeff, kind, sites, scale * dt)
    return circuit
# endregion trotter_circuit


def trotter_error(order: int, steps: int, t: float = 1.0) -> float:
    """计算 Trotter 线路与精确时间演化算符的谱范数误差。"""
    got = np.asarray(trotter_circuit(order, steps, t).matrix())
    exact = expm(-1j * float(t) * tfim_matrix(4, 1.0, 1.0))
    return float(np.linalg.norm(got - exact, ord=2))


def _error_table() -> dict[str, list[float]]:
    """计算各步数的一阶和二阶谱范数误差。"""
    order1 = [trotter_error(1, steps) for steps in _STEPS]
    order2 = [trotter_error(2, steps) for steps in _STEPS]
    return {"一阶误差": order1, "二阶误差": order2}


def _slope(errors: list[float]) -> float:
    """对步数 2 到 32 的误差做对数拟合，返回斜率。"""
    rs = np.array([2, 4, 8, 16, 32], dtype=np.float64)
    vals = np.array(errors[1:], dtype=np.float64)
    return float(np.polyfit(np.log(rs), np.log(vals), 1)[0])


def _check_table(table: dict[str, list[float]]) -> dict[str, float]:
    """对照参考误差和收敛斜率。"""
    paired = (
        ("一阶误差", _ORDER1_REF, -1.2, -0.8),
        ("二阶误差", _ORDER2_REF, -2.2, -1.8),
    )
    slopes: dict[str, float] = {}
    for key, reference, low, high in paired:
        for got, target in zip(table[key], reference):
            if abs(got - target) / target > 1e-2:
                raise AssertionError("Trotter 谱范数误差偏离参考值")
        slope = _slope(table[key])
        if not low <= slope <= high:
            raise AssertionError("Trotter 收敛斜率超出预期区间")
        slopes[key] = slope
    return {"一阶斜率": slopes["一阶误差"], "二阶斜率": slopes["二阶误差"]}


def _save_plot(table: dict[str, list[float]], path: str | Path) -> str:
    """把对数收敛曲线保存到指定路径。"""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.0, 3.6))
    axis.loglog(_STEPS, table["一阶误差"], marker="o", label="一阶")
    axis.loglog(_STEPS, table["二阶误差"], marker="s", label="二阶")
    axis.set_xlabel("Trotter 步数")
    axis.set_ylabel("谱范数误差")
    axis.legend()
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    plt.close(figure)
    return out.as_posix()


def demo() -> dict[str, list[float] | float]:
    """课堂演示：计算一阶和二阶 Trotter 误差及收敛斜率。"""
    table = _error_table()
    slopes = _check_table(table)
    return {**table, **slopes}


def lab(
    out_path: str | Path | None = None,
    out_dir: str | Path = "outputs",
) -> dict[str, list[float] | float | str]:
    """课后实验：重复收敛表，并保存对数误差曲线。"""
    target = Path(out_dir) / "l10_trotter.png" if out_path is None else Path(out_path)
    report = demo()
    report["图像路径"] = _save_plot(
        {"一阶误差": list(report["一阶误差"]), "二阶误差": list(report["二阶误差"])},
        target,
    )
    return report
