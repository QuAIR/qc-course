# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""两比特超密编码。"""

from __future__ import annotations

import numpy as np

from example.utils import tc

MESSAGES = ("00", "01", "10", "11")


# region superdense_circuit
def superdense_circuit(message: str) -> np.ndarray:
    """构造超密编码线路，返回 Bob 解码后的计算基概率。"""
    circuit = tc.Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    if message[0] == "1":
        circuit.z(0)
    if message[1] == "1":
        circuit.x(0)
    circuit.cnot(0, 1)
    circuit.h(0)
    probs = np.real(np.asarray(circuit.probability(), dtype=np.float64))
    return probs
# endregion superdense_circuit


def decode_stats(message: str) -> dict:
    """返回给定两比特消息的解码概率与命中概率。"""
    probs = superdense_circuit(message)
    index = int(message, 2)
    return {
        "消息": message,
        "命中概率": float(probs[index]),
        "概率": [float(p) for p in probs],
    }


def demo() -> dict:
    """演示四条超密编码消息都能被准确解码。"""
    hits = {message: decode_stats(message)["命中概率"] for message in MESSAGES}
    return {"命中概率": hits, "最小命中概率": float(min(hits.values()))}
