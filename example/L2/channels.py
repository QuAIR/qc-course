# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""振幅阻尼、退极化和相位阻尼的 Kraus 表示。

退极化参数 p 对应 (1-p) rho + p I/2。
TensorCircuit 的 depolarizingchannel(px, py, pz) 使用 px = py = pz = p/4。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


def channel_ops(kind: str, param: float):
    """构造振幅阻尼、退极化或相位阻尼信道的 Kraus 算符。"""
    value = float(param)
    if kind == "amplitude":
        return tc.channels.amplitudedampingchannel(value, p=1.0)
    if kind == "depolarizing":
        quarter = value / 4.0
        return tc.channels.depolarizingchannel(quarter, quarter, quarter)
    if kind == "phase":
        return tc.channels.phasedampingchannel(value)
    raise ValueError("未知信道类型")


# region kraus_channels
def kraus_channels(kind: str, param: float) -> dict:
    """检验 Kraus 完备性，并把信道作用到 |+>。"""
    ops = channel_ops(kind, param)
    mats = [np.asarray(gate.tensor, dtype=np.complex128).reshape(2, 2) for gate in ops]
    acc = np.zeros((2, 2), dtype=np.complex128)
    for mat in mats:
        acc = acc + mat.conj().T @ mat
    dmc = tc.DMCircuit(1)
    dmc.h(0)
    dmc.general_kraus(ops, 0)
    rho = np.asarray(dmc.densitymatrix(), dtype=np.complex128)
    err = float(np.linalg.norm(acc - np.eye(2, dtype=np.complex128)))
    return {"完备性误差": err, "输出密度矩阵": rho}
# endregion kraus_channels


def demo() -> dict:
    """返回三种信道作用在 |+> 上的完备性误差。"""
    specs = (
        ("振幅阻尼", "amplitude", 0.3),
        ("退极化", "depolarizing", 0.2),
        ("相位阻尼", "phase", 0.25),
    )
    out = {}
    for label, kind, param in specs:
        result = kraus_channels(kind, param)
        out[label] = {
            "参数": param,
            "完备性误差": result["完备性误差"],
            "输出密度矩阵": result["输出密度矩阵"],
        }
    return out
