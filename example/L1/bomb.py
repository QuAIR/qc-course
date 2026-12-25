# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""Elitzur-Vaidman 炸弹测试。

基本马赫曾德尔协议里，活炸弹的爆炸概率为 0.5，无爆炸探测概率为 0.25，不确定概率为 0.25。
哑弹始终进入亮端口。

芝诺协议每步使用 RY(pi/n)。该门把 |0> 变为 cos(pi/(2n))|0> + sin(pi/(2n))|1>。
每步投影回 |0> 的存活概率是 cos(pi/(2n)) 的平方，n 步之后为 cos(pi/(2n)) 的 2n 次方。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


# region elitzur_vaidman_basic
def elitzur_vaidman_basic() -> dict:
    """计算活炸弹与哑弹在马赫曾德尔干涉仪中的概率。"""
    results = {}
    for live, name in ((True, "活炸弹"), (False, "哑弹")):
        circ = tc.Circuit(2)
        circ.h(0)
        if live:
            circ.cnot(0, 1)
        circ.h(0)
        z0 = float(np.real(circ.expectation_ps(z=[0])))
        z1 = float(np.real(circ.expectation_ps(z=[1])))
        zz = float(np.real(circ.expectation_ps(z=[0, 1])))
        results[name] = {
            "爆炸": (1.0 - z1) / 2.0,
            "无爆炸探测": (1.0 - z0 + z1 - zz) / 4.0,
            "不确定": (1.0 + z0 + z1 + zz) / 4.0,
            "亮端口": (1.0 + z0) / 2.0,
        }
    return results
# endregion elitzur_vaidman_basic


# region zeno_bomb_tester
def zeno_bomb_tester(n: int) -> float:
    """逐步投影得到芝诺协议的无爆炸存活概率。"""
    theta = np.pi / float(n)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    survival = 1.0
    for _ in range(int(n)):
        dmc = tc.DMCircuit(1, dminputs=rho)
        dmc.ry(0, theta=theta)
        evolved = np.asarray(dmc.densitymatrix(), dtype=np.complex128)
        prob0 = float(np.real(evolved[0, 0]))
        survival *= prob0
        rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    return survival
# endregion zeno_bomb_tester


def zeno_dud_dark_port(n: int) -> float:
    """哑弹不做测量时，连续小旋转后落在 |1> 的概率。"""
    circ = tc.Circuit(1)
    theta = np.pi / float(n)
    for _ in range(int(n)):
        circ.ry(0, theta=theta)
    return (1.0 - float(np.real(circ.expectation_ps(z=[0])))) / 2.0


def demo() -> dict:
    """返回基本协议概率和若干步数下的芝诺存活概率。"""
    survival = {f"N={n}": zeno_bomb_tester(n) for n in (1, 2, 10, 50)}
    return {"基本协议": elitzur_vaidman_basic(), "芝诺存活": survival}
