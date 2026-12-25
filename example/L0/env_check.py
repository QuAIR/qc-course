# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""运行环境检查。"""

from __future__ import annotations

import platform

import numpy as np
import scipy

from example.utils import state_fidelity, tc


# region check_env
def check_env() -> dict:
    """检查解释器、科学计算库版本、后端和贝尔态保真度。"""
    circ = tc.Circuit(2)
    circ.h(0)
    circ.cnot(0, 1)
    psi = np.asarray(circ.state(), dtype=np.complex128).reshape(-1)
    rho = np.outer(psi, np.conjugate(psi))
    exact = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    target = np.outer(exact, np.conjugate(exact))
    return {
        "Python版本": platform.python_version(),
        "平台": platform.platform(),
        "tensorcircuit版本": tc.__version__,
        "numpy版本": np.__version__,
        "scipy版本": scipy.__version__,
        "后端": str(tc.backend.name),
        "贝尔态保真度": state_fidelity(rho, target),
    }
# endregion check_env


def demo() -> dict:
    """返回环境检查结果。"""
    return check_env()
