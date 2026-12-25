# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""QAOA 的离线读出缓解与腾讯量子云提交接口。"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Callable, Sequence

import numpy as np
from tensorcircuit.cloud import apis
from tensorcircuit.results.readout_mitigation import ReadoutMit

from example.L9.qaoa import (
    CLOUD_LAB_PARAMS,
    approx_ratio_from_counts,
    approx_ratio_from_probs,
    noisy_ratio,
    qaoa_circuit,
    readout_confusion,
)
from example.utils import sample_bitstrings, tc

DEFAULT_DEVICE = "tianji_s2"
PROVIDER = "tencent"
OFFLINE_SEED = 909


def require_token() -> None:
    """确认云平台凭证存在，且不读取或打印凭证内容。"""
    if "TC_TOKEN" in os.environ and "TC_TOKEN_TENCENT" in os.environ:
        print("提示：环境变量 TC_TOKEN 与 TC_TOKEN_TENCENT 同时存在，TC_TOKEN 优先生效。")
    if apis.get_token(provider=PROVIDER) is None:
        raise RuntimeError(
            "未检测到云平台访问凭证，请按《腾讯量子云实验教案》获取凭证并设置环境变量 TC_TOKEN_TENCENT。"
        )


# region submit
def submit(
    params: Sequence[float],
    device: str = DEFAULT_DEVICE,
    shots: int = 8192,
    dry_run: bool = False,
) -> Any:
    """提交 QAOA 任务到腾讯量子云，可选干运行。"""
    require_token()
    return apis.submit_task(
        provider=PROVIDER,
        device=device,
        circuit=qaoa_circuit(params),
        shots=shots,
        enable_qos_qubit_mapping=True,
        enable_qos_gate_decomposition=True,
        qos_dry_run=dry_run,
    )
# endregion submit


# region fetch
def fetch(task: Any) -> tuple[Any, Any]:
    """读取云任务的原始计数和平台缓解计数。"""
    return (
        task.results(blocked=True),
        task.results(blocked=True, mitigated=True),
    )
# endregion fetch


# region mitigate
def mitigate(
    counts: dict[str, int],
    execute: Callable[..., list[dict[str, int]]],
    qubits: Sequence[int] = (0, 1, 2),
) -> dict[str, float]:
    """用局部读出标定对计数做约束最小二乘缓解。"""
    mit = ReadoutMit(execute)
    mit.cals_from_system(list(qubits), shots=8192, method="local")
    np.random.seed(OFFLINE_SEED)
    corrected = mit.apply_correction(
        counts,
        list(qubits),
        method="constrained_least_square",
    )
    return corrected
# endregion mitigate


def _circuit_list(circuits: tc.Circuit | Sequence[tc.Circuit]) -> list[tc.Circuit]:
    """把单个线路或线路序列统一成列表。"""
    if isinstance(circuits, tc.Circuit):
        return [circuits]
    return list(circuits)


def offline_execute(
    circuits: tc.Circuit | Sequence[tc.Circuit],
    shots: int = 8192,
) -> list[dict[str, int]]:
    """用精确概率加百分之二读出翻转抽样，种子随线路序号固定。"""
    results: list[dict[str, int]] = []
    for index, circuit in enumerate(_circuit_list(circuits)):
        state = np.asarray(circuit.state())
        n_qubits = int(round(np.log2(state.shape[0])))
        probs = readout_confusion(np.abs(state) ** 2, 0.02)
        rng = np.random.default_rng(OFFLINE_SEED + index)
        results.append(sample_bitstrings(probs, shots, rng, n_qubits))
    return results


def _pack_result(
    raw_counts: dict[str, float],
    mit_counts: dict[str, float],
    params: Sequence[float],
) -> dict[str, Any]:
    """整理理想、原始、缓解和噪声模型近似比。"""
    ideal_probs = np.abs(np.asarray(qaoa_circuit(params).state())) ** 2
    noisy, _prob = noisy_ratio(params)
    return {
        "理想近似比": float(approx_ratio_from_probs(ideal_probs)),
        "原始近似比": float(approx_ratio_from_counts(raw_counts)),
        "缓解后近似比": float(approx_ratio_from_counts(mit_counts)),
        "噪声模型近似比": float(noisy),
        "原始计数": raw_counts,
        "缓解后计数": mit_counts,
    }


def run(
    mode: str = "offline",
    device: str = DEFAULT_DEVICE,
    shots: int = 8192,
    dry_run: bool = False,
) -> dict[str, Any]:
    """按离线抽样或云提交运行一层 QAOA，并返回近似比与计数。"""
    params = CLOUD_LAB_PARAMS[1]
    if mode == "offline":
        raw_counts = offline_execute([qaoa_circuit(params)], shots=shots)[0]
        mit_counts = mitigate(raw_counts, offline_execute, qubits=(0, 1, 2))
        return _pack_result(raw_counts, mit_counts, params)
    if mode == "cloud":
        task = submit(params, device=device, shots=shots, dry_run=dry_run)
        if dry_run:
            info = task.details(blocked=True)
            state = info.get("state", "unknown")
            print(f"任务状态：{state}")
            optimization = info.get("optimization")
            if isinstance(optimization, dict) and "pairs" in optimization:
                print(f"比特映射：{optimization['pairs']}")
            return {"任务状态": state}
        raw_counts, mit_counts = fetch(task)
        return _pack_result(raw_counts, mit_counts, params)
    raise ValueError("模式必须是 offline 或 cloud")


def demo() -> dict[str, Any]:
    """课堂演示：离线执行读出缓解流程。"""
    return run(mode="offline")


def lab() -> dict[str, Any]:
    """课后实验：以 8192 次采样重复离线读出缓解。"""
    return run(mode="offline", shots=8192)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口，支持离线抽样与云平台干运行。"""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m example.L9.qaoa_cloud")
    parser.add_argument("--mode", choices=("offline", "cloud"), default="offline")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(
        mode=args.mode,
        device=args.device,
        shots=args.shots,
        dry_run=args.dry_run,
    )
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
