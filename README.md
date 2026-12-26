# 《量子计算理论与实践》课程资料

- [教学大纲](量子计算理论与实践-教学大纲.pdf) 介绍课程目标、各讲内容、学时分配和考核方式。
- [教师教案](量子计算理论与实践-教师教案.pdf) 包含第 0 至 10 讲的教学设计、讲义和习题。
- [实训方案及案例](量子计算理论与实践-实训方案及案例.pdf) 介绍四个实践模块、综合项目选题和评价要点。
- [example/](example/) 收录配套的 TensorCircuit 示例代码。各讲的运行命令见[示例说明](example/README.md)。

三份 PDF 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans) 许可。示例代码由 QuAIR team 以 [Apache-2.0](example/LICENSE) 许可发布。

## 安装与自检

下载并解压后，在包含 `example/` 的目录打开终端。以下命令用 Conda 创建独立的 Python 3.12 环境，安装依赖并运行自检。

```bash
conda create -n tc-course python=3.12 -y
conda activate tc-course
python -m pip install -r example/requirements.txt
python -m example.L0
```

输出中显示后端为 `numpy`、贝尔态保真度为 `1.000000`，即表示自检通过。本地实验无需云平台账号。
