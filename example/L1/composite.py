# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""两比特直积态与贝尔态的约化纯度。

直积态 |+>|0> 约化后仍是纯态，纯度是 1。
四个贝尔态约化到任一比特后都是最大混合态，纯度是 0.5。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc


# region subsystem_purity
def subsystem_purity() -> dict:
    """计算直积态与四个贝尔态约化到第一个量子比特后的纯度。"""
    specs = (("直积态", 0, 0, 0), ("Phi正", 0, 1, 0), ("Phi负", 1, 1, 0),
             ("Psi正", 0, 1, 1), ("Psi负", 1, 1, 1))
    purities = {}
    for label, zgate, entangle, xgate in specs:
        circ = tc.Circuit(2)
        circ.h(0)
        if zgate:
            circ.z(0)
        if entangle:
            circ.cnot(0, 1)
        if xgate:
            circ.x(1)
        rho = np.asarray(tc.quantum.reduced_density_matrix(circ.state(), cut=[1]))
        purities[label] = float(np.real(np.trace(rho @ rho)))
    return purities
# endregion subsystem_purity


def demo() -> dict:
    """返回直积态和四个贝尔态的约化纯度。"""
    return subsystem_purity()
