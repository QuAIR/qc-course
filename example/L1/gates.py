# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""单比特门恒等式。

比较 HZH 与 X、HXH 与 Z、SS 与 Z、TT 与 S，以及 HYH 与 -Y。
每条恒等式同时给出精确矩阵误差和全局相位不变误差。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


# region verify_identities
def gate_matrix(ops: str) -> np.ndarray:
    """按字符序列施加单比特门并返回线路的幺正矩阵。"""
    circ = tc.Circuit(1)
    for op in ops:
        getattr(circ, op.lower())(0)
    return np.asarray(circ.matrix(), dtype=np.complex128)

def verify_identities() -> dict:
    """核验五条单比特门恒等式的精确误差与全局相位不变误差。"""
    pairs = (("HZH", "X", 1.0), ("HXH", "Z", 1.0), ("SS", "Z", 1.0),
             ("TT", "S", 1.0), ("HYH", "Y", -1.0))
    found = {}
    for left, right, sign in pairs:
        got, exp = gate_matrix(left), sign * gate_matrix(right)
        exact = float(np.linalg.norm(got - exp))
        overlap = np.vdot(np.ravel(exp), np.ravel(got))
        phased = float(np.linalg.norm(got - overlap / np.abs(overlap) * exp))
        name = left + "=" + (right if sign > 0.0 else "-" + right)
        found[name] = {"精确误差": exact, "相位不变误差": phased}
    return found
# endregion verify_identities


def demo() -> dict:
    """返回每条恒等式的最大矩阵误差。"""
    found = verify_identities()
    return {
        name: float(max(item["精确误差"], item["相位不变误差"]))
        for name, item in found.items()
    }
