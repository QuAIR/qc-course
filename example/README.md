# 《量子计算理论与实践》配套示例代码（example）

本目录包含课程第 0 讲至第 10 讲的全部 TensorCircuit 教学演示与课后实验源码，可以单独分发和运行。所有模块默认使用 `tensorcircuit-ng` 的 `numpy` 后端、`complex128` 精度与 `plain` 张量收缩器，无需 GPU 或额外第三方收缩器。

## 1. 环境准备

请使用 Python 3.12 新建独立虚拟环境，并在 **`example/` 所在的父目录**下安装依赖：

```bash
conda create -n tc-course python=3.12 -y
conda activate tc-course
python -m pip install -r example/requirements.txt
```

只做本地实验时也可精简安装。第 9 讲的离线读出误差缓解需要 `qiskit` 计算边缘分布。

```bash
python -m pip install tensorcircuit-ng==1.10.0 numpy scipy matplotlib qiskit==2.6.2
```

注意：切勿与旧版同名包 `tensorcircuit`（0.12.0）混装在同一环境中。

## 2. 运行方式

所有命令均在 **`example/` 的父目录**下通过 `python -m` 执行：

```bash
# 检查环境，确认后端为 numpy，贝尔态保真度为 1.000000
python -m example.L0

# 依次运行第 1 讲全部模块的课堂演示 demo()
python -m example.L1

# 运行第 4 讲指定模块的课堂演示 demo()
python -m example.L4 teleport

# 运行第 1 讲所有定义了课后实验入口 lab() 的模块（自动跳过仅含 demo() 的模块）
python -m example.L1 --lab

# 指定模块运行课后实验，并将生成图像输出到指定目录（默认写入当前目录下的 outputs/）
python -m example.L1 bloch --lab --out outputs
```

## 3. 目录与模块结构

- `utils.py`：后端初始化、中心差分与参数移位梯度、手写 Adam 优化器、Uhlmann 保真度、采样与命令行入口。
- `models.py`：一维横场 Ising 模型哈密顿量矩阵、泡利项列表与精确基态能量，以及任意泡利串在全空间上的矩阵。
- `L0`（环境自检）：`env_check`
- `L1`（量子计算公设与基础）：`bloch`\*, `gates`, `measurement`, `composite`, `bomb`
- `L2`（混合态与量子信道）：`density`, `partial_trace`, `channels`, `choi`, `noise`\*
- `L3`（距离测度与态区分）：`distance`, `discrimination`\*, `data_processing`
- `L4`（纠缠理论与量子协议）：`superdense`, `teleport`, `entanglement`, `chsh_test`
- `L5`（量子超映射与量子梳）：`superchannel`
- `L6`（量子非局域性与密钥分发）：`chsh_game`, `e91`\*
- `L7`（量子线路分解与早期算法）：`circuits`, `deutsch`, `simon`\*
- `L8`（傅里叶变换、相位估计、Shor 与 Grover）：`qft`, `qpe`, `shor`, `grover`
- `L9`（变分量子算法与量子机器学习）：`vqe`\*, `gradients`\*, `qnn`\*, `qaoa`\*, `qaoa_cloud`\*
- `L10`（哈密顿量量子模拟）：`trotter`\*, `qdrift`\*

带 `*` 的模块同时提供 `demo()` 与 `lab()`；其中 `L1/bloch`、`L2/noise` 与 `L10/trotter` 的 `lab()` 会在 `outputs/`（或 `--out` 指定目录）下输出 PNG 图像。

## 4. 云端实验说明

第 9 讲的云端操作为选做内容。《腾讯量子云实验教案》未随附，完成本地实验无需该材料。

`example/L9/qaoa_cloud.py` 默认以离线噪声模型运行（`--mode offline`），无需联网或配置凭证：

```bash
python -m example.L9.qaoa_cloud --mode offline --shots 8192
```

如需切换 `--mode cloud` 执行云端编译检查（`--dry-run`）或真机提交，访问凭证仅由 `tensorcircuit-ng` 从系统环境变量 `TC_TOKEN_TENCENT` 读取，请勿在任何源码文件中写入 token 或调用 `set_token`。
