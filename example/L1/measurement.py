# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""计算基测量的玻恩规则。

RY(pi/4) 作用在 |0> 上得到 cos(pi/8)|0> + sin(pi/8)|1>。
采样使用固定种子，频率应接近这两个振幅的平方。
"""

from __future__ import annotations

import numpy as np

from example.utils import tc

SEED = 2026


# region born_sampling
def born_sampling(shots: int = 10000) -> dict:
    """用 RY(pi/4) 制备 cos(pi/8)|0> + sin(pi/8)|1> 并比较采样频率。"""
    circ = tc.Circuit(1)
    circ.ry(0, theta=np.pi / 4.0)
    rng = np.random.default_rng(SEED)
    counts = np.asarray(
        circ.sample(
            batch=int(shots),
            allow_state=True,
            format="count_vector",
            random_generator=rng,
        ),
        dtype=np.float64,
    )
    freq = counts / float(shots)
    theory = np.array([np.cos(np.pi / 8.0) ** 2, np.sin(np.pi / 8.0) ** 2])
    deviation = float(np.max(np.abs(freq - theory)))
    return {"频率": freq, "理论概率": theory, "最大偏差": deviation}
# endregion born_sampling


def demo() -> dict:
    """返回一万次采样与玻恩规则的比较。"""
    return born_sampling()
