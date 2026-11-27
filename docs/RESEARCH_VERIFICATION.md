# 科研功能验收记录

本文是对应版本的历史记录。当前实现和实验见 [科研可靠性验收](RELIABILITY_VERIFICATION.md)。

日期为 2026-11-27（Asia/Shanghai）。本轮在 Windows 的 Conda `power-ml` 上执行，使用 Python 3.11.18、PyTorch 2.14.1+cu126、PyG 2.8.1 和 RTX 4060 Laptop。依赖声明和 `uv.lock` 沿用基线。本轮执行日志、数据、权重和激活保存在本地 `.workspace/p1-verification/`。

## 测试与实际运行

| 路径 | 实际结果 |
| --- | --- |
| 修改前 `pytest -q` | 27 通过，0 失败 |
| 完整 `pytest -vv`，指定真实 AC-CFM 路径 | 43 通过，0 失败，0 跳过。PyTorch 发出一条上游 TorchScript 弃用提示 |
| `gridml demo --epochs 12 --count 64` | 原六个任务在 CPU 训练并导出结果 |
| 新科研配置，CPU 12 epoch、CUDA 3 epoch | Edge-aware GNN、EventTemporal、异构图、Physics Loss、内部 Probe 共五条配置在两个设备上完成训练、Checkpoint 和推理 |
| AC-CFM 本地真实导出 | 上游走读验证 16 个 Schema 2 带计划场景。集成测试另外核对 Schema 1 和 Schema 2，以及篡改检查。完成独立样本切分和 6 epoch 试验 |
| 外部 MATPOWER 8.1 `runpf` | 8 个解析两母线算例共 32 项独立比对通过 |
| Ruff、锁文件、wheel | 静态检查、格式检查、依赖锁检查和独立安装 CLI 验证通过 |

核心复现命令如下。真实数据集成测试依赖本机另行提供的上游路径。MATLAB/MATPOWER 仅用于独立方程验证。

~~~powershell
$env:GRIDML_ACCFM_ROOT = 'D:\ac-cfm-platform'
.\scripts\power-ml.ps1 -m pytest -vv
.\scripts\power-ml.ps1 -m gridml demo --workspace .workspace/p1-verification/demo-cpu --epochs 12 --count 64
.\scripts\power-ml.ps1 scripts/run_research_smoke.py --workspace .workspace/p1-verification/research-smoke-cpu --device cpu --epochs 12
.\scripts\power-ml.ps1 scripts/run_research_smoke.py --workspace .workspace/p1-verification/research-smoke-cuda --device cuda --epochs 3
.\scripts\power-ml.ps1 -m ruff check src tests scripts
.\scripts\power-ml.ps1 -m ruff format --check src tests scripts
uv lock --check --python "$env:USERPROFILE\.conda\envs\power-ml\python.exe"
.\scripts\power-ml.ps1 -m hatchling build -t wheel
~~~

真实 AC-CFM 使用上游 `runs/final-quality-20261126-long-r2/group-1-pilot-traced` 的前 16 个场景，按目录名排序。先运行上游 `python/read_run.py --require-plan`，再运行 `gridml ingest --adapter ac-cfm --frequency 60` 和 `gridml run --config configs/cascade-accfm.yaml`。以 `scripts/check_matpower_reference.py --matlab <已安装的 matlab.exe> --matpower <MATPOWER 根目录> --output <结果目录>` 复现独立求解器核验。

## 结果与解释

- 真实 AC-CFM 数据指纹为 `87465e6a7225efe1a8a939d0d7d9c8ab277125710026d259db43fbe69c3362c1`。样本来自同一个 IEEE 118 母线拓扑和冻结工况。按初始故障隔离，训练、验证、测试为 7、2、2 个 Episode。其余 5 个窗口长度不足，原数据和排除原因仍保留。窗口使用 8 个输入观测和 12 个后续日志步。
- 测试集有 4,428 个有效支路–日志步标签，其中 2 个正例。AP 为 0.00448，ROC-AUC 为 0.754，F1 为 0。该结果验证数据接入、事件对齐和训练路径。结论受类别稀疏、窗口筛选和同一网架限制。更值得投入的是补齐包含二次跳闸的独立工况和网架，保留各组基率，并评估按 Episode 聚合的排序指标。
- 独立 MATPOWER 参考比较的最大电压幅值偏差约为 6.93×10⁻¹⁴ p.u.，最大相角偏差约为 3.38×10⁻¹⁴ rad，最大端口功率偏差约为 3.51×10⁻¹¹ MW/Mvar。此结果验证解析参考。启用 Physics Loss 的模型在 7 个测试样本中仍有 0 个满足全部物理容差，不能由监督误差推断物理可行性。
- 激活和干预测试证明身份、布局、帧位置、目标和 Hook 生命周期可以审查。Probe 结果可用于表征分析，因果使用需要独立的干预假设、对照和重复验证。

## 本地证据索引

- `baseline-pytest.txt`、`tests-final.txt`、`demo-final.txt`
- `research-smoke-cpu/summary.json`、`research-smoke-cuda/summary.json`、`smoke-0.txt`
- `accfm-final.txt`、`accfm-final/experiments/traced/experiment.json`、`predictions.json`
- `matpower/comparison.json`、`matpower/matlab.log`

发布前实验记录保留运行时的基线 Git 提交、工作区状态和实际源码 SHA-256。未执行分布式训练、工业规模性能、跨真实网络泛化、物理时间外推或完整路径级因果分析。逐机组物理出力约束、正式 AC OPF 代理验证和带时标导入需要另外设计。
