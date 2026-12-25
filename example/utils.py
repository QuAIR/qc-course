# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""课程示例代码公共工具：后端初始化、数值梯度、Adam 优化与命令行入口。"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from typing import Any, Callable, Sequence

import numpy as np
import tensorcircuit as tc

tc.set_backend("numpy")
tc.set_dtype("complex128")
tc.set_contractor("plain")


def _format_value(val: Any) -> str:
    if isinstance(val, float | np.floating):
        return f"{float(val):.6f}"
    if isinstance(val, int | np.integer | bool | str):
        return str(val)
    if isinstance(val, np.ndarray):
        return np.array2string(val, precision=4, suppress_small=True, separator=", ")
    if isinstance(val, dict):
        inner = "，".join(f"{k}={_format_value(v)}" for k, v in val.items())
        return "{" + inner + "}"
    if isinstance(val, list | tuple):
        inner = ", ".join(_format_value(v) for v in val)
        return "[" + inner + "]"
    return str(val)


def central_diff_grad(
    fn: Callable[[np.ndarray], float],
    params: Sequence[float] | np.ndarray,
    h: float = 1e-4,
) -> np.ndarray:
    """用中心差分计算标量函数对参数向量的梯度。"""
    x = np.asarray(params, dtype=np.float64)
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += h
        xm[idx] -= h
        grad[idx] = (float(fn(xp)) - float(fn(xm))) / (2.0 * h)
    return grad


# region parameter_shift_grad
def parameter_shift_grad(
    fn: Callable[[np.ndarray], float],
    params: Sequence[float] | np.ndarray,
    shift: float = np.pi / 2.0,
) -> np.ndarray:
    """用参数移位规则计算单泡利生成元旋转门线路的精确梯度。"""
    x = np.asarray(params, dtype=np.float64)
    grad = np.zeros_like(x)
    scale = 2.0 * float(np.sin(shift))
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += shift
        xm[idx] -= shift
        grad[idx] = (float(fn(xp)) - float(fn(xm))) / scale
    return grad
# endregion parameter_shift_grad


def adam_minimize(
    fn: Callable[[np.ndarray], float],
    x0: Sequence[float] | np.ndarray,
    steps: int = 60,
    lr: float = 0.035,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """使用手写 Adam 优化器最小化标量目标函数。"""
    x = np.array(x0, dtype=np.float64, copy=True)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    b1, b2 = betas
    g_eval = grad_fn if grad_fn is not None else (lambda p: central_diff_grad(fn, p))
    history: list[float] = [float(fn(x))]
    for t in range(1, steps + 1):
        g = np.asarray(g_eval(x), dtype=np.float64)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        history.append(float(fn(x)))
    return {"x": x, "fun": history[-1], "history": history}


# region state_fidelity
def state_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """计算两个密度矩阵的 Uhlmann 保真度平方值（兼容秩亏纯态）。"""
    rho_h = 0.5 * (rho + rho.conj().T)
    sigma_h = 0.5 * (sigma + sigma.conj().T)
    vals, vecs = np.linalg.eigh(rho_h)
    sqrt_vals = np.sqrt(np.clip(vals, 0.0, None))
    sqrt_rho = (vecs * sqrt_vals) @ vecs.conj().T
    mid = sqrt_rho @ sigma_h @ sqrt_rho
    mid_h = 0.5 * (mid + mid.conj().T)
    m_vals = np.linalg.eigvalsh(mid_h)
    tr_sqrt = float(np.sum(np.sqrt(np.clip(m_vals, 0.0, None))))
    return tr_sqrt * tr_sqrt
# endregion state_fidelity


def sample_bitstrings(
    probs: np.ndarray,
    shots: int,
    rng: np.random.Generator,
    num_qubits: int,
) -> dict[str, int]:
    """按给定概率分布采样比特串计数字典。"""
    p = np.clip(np.real(probs), 0.0, None)
    p = p / np.sum(p)
    outcomes = rng.choice(len(p), size=shots, p=p)
    counts_arr = np.bincount(outcomes, minlength=len(p))
    return {
        format(idx, f"0{num_qubits}b"): int(cnt)
        for idx, cnt in enumerate(counts_arr)
        if cnt > 0
    }


def run_cli(
    package_name: str,
    modules: Sequence[str],
    argv: Sequence[str] | None = None,
) -> int:
    """统一执行各讲命令行演示或实验入口。"""
    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")
    os.environ.setdefault("MPLBACKEND", "Agg")

    parser = argparse.ArgumentParser(
        prog=f"python -m {package_name}",
        description=f"{package_name} 示例运行入口",
    )
    parser.add_argument(
        "module",
        nargs="?",
        default=None,
        help=f"可选模块名（可选值：{', '.join(modules)}）",
    )
    parser.add_argument(
        "--lab",
        action="store_true",
        help="运行课后实验入口 lab()（默认运行课堂演示 demo()）",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="课后实验图像输出目录（默认写入当前目录下的 outputs/）",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.module is not None:
        if args.module not in modules:
            raise SystemExit(
                f"未知模块 '{args.module}'，可选模块为：{', '.join(modules)}"
            )
        loaded = [(args.module, importlib.import_module(f"{package_name}.{args.module}"))]
    else:
        loaded = [(name, importlib.import_module(f"{package_name}.{name}")) for name in modules]

    if args.lab and args.module is None:
        skipped = [name for name, mod in loaded if not callable(getattr(mod, "lab", None))]
        runnable = [(name, mod) for name, mod in loaded if callable(getattr(mod, "lab", None))]
        if skipped:
            print(f"跳过未定义 lab() 的模块: {', '.join(skipped)}")
        if not runnable:
            print(f"{package_name} 未定义独立课后实验入口 lab()，请不带 --lab 运行课堂演示。")
            return 0
        loaded = runnable

    fn_name = "lab" if args.lab else "demo"
    for name, mod in loaded:
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            raise SystemExit(f"模块 {package_name}.{name} 未定义 {fn_name}()")
        print(f"=== {package_name}.{name} ({fn_name}) ===")
        call_kwargs: dict[str, Any] = {}
        if args.lab and args.out is not None:
            params = inspect.signature(fn).parameters
            if "out_dir" in params:
                call_kwargs["out_dir"] = args.out
        result = fn(**call_kwargs)
        if isinstance(result, dict):
            for k, v in result.items():
                print(f"{k}: {_format_value(v)}")
        else:
            print(f"结果: {_format_value(result)}")
    return 0
