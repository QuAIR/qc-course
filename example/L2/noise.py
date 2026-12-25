# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""噪声下的纯度与布洛赫向量。

退极化信道取 (1-p) rho + p I/2，对应 depolarizingchannel(p/4, p/4, p/4)。
|0> 的输出纯度是 (1+(1-p)^2)/2。

振幅阻尼把布洛赫向量 (rx, ry, rz) 变为
(sqrt(1-gamma) rx, sqrt(1-gamma) ry, gamma + (1-gamma) rz)。
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np

from example.utils import tc


def _pyplot():
    """加载不弹出窗口的 matplotlib。"""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# region depolarizing_purity
def depolarizing_purity(p: float) -> float:
    """计算 |0> 经退极化信道 (1-p) rho + p I/2 后的纯度。"""
    quarter = float(p) / 4.0
    dmc = tc.DMCircuit(1)
    dmc.general_kraus(tc.channels.depolarizingchannel(quarter, quarter, quarter), 0)
    rho = np.asarray(dmc.densitymatrix(), dtype=np.complex128)
    return float(np.real(np.trace(rho @ rho)))
# endregion depolarizing_purity


# region amplitude_damping_bloch
def amplitude_damping_bloch(theta: float, phi: float, gammas: np.ndarray) -> np.ndarray:
    """记录振幅阻尼过程中布洛赫向量随参数的变化。"""
    circ = tc.Circuit(1)
    circ.ry(0, theta=float(theta))
    circ.rz(0, theta=float(phi))
    psi = np.asarray(circ.state(), dtype=np.complex128).reshape(-1)
    rho0 = np.outer(psi, np.conjugate(psi))
    rows = []
    for gamma in np.asarray(gammas, dtype=np.float64):
        dmc = tc.DMCircuit(1, dminputs=rho0)
        dmc.general_kraus(tc.channels.amplitudedampingchannel(float(gamma), p=1.0), 0)
        rows.append(
            [
                float(np.real(dmc.expectation_ps(x=[0]))),
                float(np.real(dmc.expectation_ps(y=[0]))),
                float(np.real(dmc.expectation_ps(z=[0]))),
            ]
        )
    return np.asarray(rows, dtype=np.float64)
# endregion amplitude_damping_bloch


def demo() -> dict:
    """返回退极化纯度曲线和振幅阻尼布洛赫轨迹。"""
    strengths = np.linspace(0.0, 1.0, 11)
    purities = np.asarray(
        [depolarizing_purity(float(item)) for item in strengths], dtype=np.float64
    )
    trajectory = amplitude_damping_bloch(float(np.pi) / 3.0, float(np.pi) / 4.0, strengths)
    return {"噪声强度": strengths, "纯度": purities, "布洛赫轨迹": trajectory}


def _save_noise_plot(data: dict, path: str | pathlib.Path) -> str:
    """把纯度曲线和布洛赫轨迹保存为 PNG。"""
    plt = _pyplot()
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    strengths = np.asarray(data["噪声强度"], dtype=np.float64)
    purities = np.asarray(data["纯度"], dtype=np.float64)
    trajectory = np.asarray(data["布洛赫轨迹"], dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    try:
        axes[0].plot(strengths, purities, marker="o")
        axes[0].set_xlabel("p")
        axes[0].set_ylabel("purity")
        axes[0].set_title("depolarizing purity")
        axes[1].plot(strengths, trajectory[:, 0], marker="o", label="rx")
        axes[1].plot(strengths, trajectory[:, 1], marker="s", label="ry")
        axes[1].plot(strengths, trajectory[:, 2], marker="^", label="rz")
        axes[1].set_xlabel("gamma")
        axes[1].set_ylabel("Bloch")
        axes[1].set_title("amplitude damping")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(out, dpi=120)
    finally:
        plt.close(fig)
    return str(out)


def lab(
    out_path: str | pathlib.Path | None = None,
    out_dir: str | pathlib.Path = "outputs",
) -> dict:
    """绘制退极化纯度与振幅阻尼布洛赫轨迹。"""
    target = pathlib.Path(out_dir) / "l2_noise.png" if out_path is None else pathlib.Path(out_path)
    data = demo()
    saved = _save_noise_plot(data, target)
    result = dict(data)
    result["图像"] = saved
    return result
