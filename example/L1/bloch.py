# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""单比特态的布洛赫向量。

RY(theta) 接 RZ(phi) 制备的态，其布洛赫向量为
(sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))。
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
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt

    return plt


# region prepare_state
def prepare_state(theta: float, phi: float):
    """用 RY 与 RZ 从 |0> 制备单比特纯态。"""
    circ = tc.Circuit(1)
    circ.ry(0, theta=float(theta))
    circ.rz(0, theta=float(phi))
    return circ
# endregion prepare_state


# region bloch_vector
def bloch_vector(circ) -> np.ndarray:
    """读取单比特线路末态的布洛赫向量。"""
    return np.asarray(
        [
            float(np.real(circ.expectation_ps(x=[0]))),
            float(np.real(circ.expectation_ps(y=[0]))),
            float(np.real(circ.expectation_ps(z=[0]))),
        ],
        dtype=np.float64,
    )
# endregion bloch_vector


def plot_bloch(vectors: dict[str, np.ndarray], path: str | pathlib.Path) -> str:
    """把布洛赫向量画到单位球上并保存 PNG。"""
    plt = _pyplot()
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.0, 6.0))
    try:
        ax = fig.add_subplot(111, projection="3d")
        mesh_u = np.linspace(0.0, 2.0 * np.pi, 40)
        mesh_v = np.linspace(0.0, np.pi, 20)
        sphere_x = np.outer(np.cos(mesh_u), np.sin(mesh_v))
        sphere_y = np.outer(np.sin(mesh_u), np.sin(mesh_v))
        sphere_z = np.outer(np.ones_like(mesh_u), np.cos(mesh_v))
        ax.plot_wireframe(sphere_x, sphere_y, sphere_z, color="0.75", linewidth=0.4)
        for name, vec in vectors.items():
            coords = np.asarray(vec, dtype=np.float64).reshape(3)
            ax.plot(
                [0.0, coords[0]],
                [0.0, coords[1]],
                [0.0, coords[2]],
                linewidth=2.0,
                label=name,
            )
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(-1.0, 1.0)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title("Bloch sphere")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out, dpi=120)
    finally:
        plt.close(fig)
    return str(out)


def demo() -> dict:
    """计算五个示例态的布洛赫向量。"""
    specs = {
        "|0>": (0.0, 0.0),
        "|1>": (float(np.pi), 0.0),
        "|+>": (float(np.pi) / 2.0, 0.0),
        "|+i>": (float(np.pi) / 2.0, float(np.pi) / 2.0),
        "一般态": (float(np.pi) / 3.0, float(np.pi) / 4.0),
    }
    vectors = {
        name: bloch_vector(prepare_state(theta, phi))
        for name, (theta, phi) in specs.items()
    }
    return {"布洛赫向量": vectors}


def lab(
    out_path: str | pathlib.Path | None = None,
    out_dir: str | pathlib.Path = "outputs",
) -> dict:
    """保存布洛赫球图像并返回向量。"""
    target = pathlib.Path(out_dir) / "l1_bloch.png" if out_path is None else pathlib.Path(out_path)
    data = demo()
    saved = plot_bloch(data["布洛赫向量"], target)
    return {"图像": saved, "布洛赫向量": data["布洛赫向量"]}
