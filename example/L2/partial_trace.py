# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""施密特系数与纠缠熵。

两比特纯态的约化密度矩阵通过对第二个比特求偏迹得到。
纠缠熵把自然对数下的量子熵除以 ln(2)，换算成比特。
贝尔态 |Phi+> 的约化态是 I/2，两个施密特系数都是 1/sqrt(2)，纠缠熵为 1。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


def bell_phi_plus() -> np.ndarray:
    """返回贝尔态 |Phi+> 的态向量。"""
    circ = tc.Circuit(2)
    circ.h(0)
    circ.cnot(0, 1)
    return np.asarray(circ.state(), dtype=np.complex128).reshape(-1)


# region schmidt_and_entropy
def schmidt_and_entropy(state: np.ndarray) -> dict:
    """计算约化密度矩阵、施密特系数和以比特为单位的纠缠熵。"""
    vec = np.asarray(state, dtype=np.complex128).reshape(-1)
    rho = tc.quantum.reduced_density_matrix(vec, cut=[1])
    rho = np.asarray(rho, dtype=np.complex128)
    coeffs = np.linalg.svd(vec.reshape(2, 2), compute_uv=False)
    entropy = float(np.real(tc.quantum.entropy(rho))) / float(np.log(2.0))
    return {"约化密度矩阵": rho, "施密特系数": np.real(coeffs), "纠缠熵": entropy}
# endregion schmidt_and_entropy


def demo() -> dict:
    """返回贝尔态的约化密度矩阵、施密特系数和纠缠熵。"""
    data = schmidt_and_entropy(bell_phi_plus())
    return {
        "约化密度矩阵": data["约化密度矩阵"],
        "施密特系数": data["施密特系数"],
        "纠缠熵": data["纠缠熵"],
    }
