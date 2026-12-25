# 《量子计算理论与实践》教师教案

- [教师教案 PDF](量子计算理论与实践-教师教案.pdf) 包含课程安排、第 0 至 10 讲的教学设计、讲义和习题，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans) 许可。
- [example/](example/) 收录配套的 TensorCircuit 示例代码，由 QuAIR team 以 [Apache-2.0](example/LICENSE) 许可发布。各讲的运行命令见[示例说明](example/README.md)。

## 安装与自检

下载并解压后，在包含 `example/` 的目录打开终端。以下命令用 Conda 创建独立的 Python 3.12 环境，安装依赖并运行自检。

```bash
conda create -n tc-course python=3.12 -y
conda activate tc-course
python -m pip install -r example/requirements.txt
python -m example.L0
```

输出中显示后端为 `numpy`、贝尔态保真度为 `1.000000`，即表示自检通过。本地实验无需云平台账号。
