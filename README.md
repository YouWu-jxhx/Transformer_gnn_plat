# GridML

GridML 是用于电力系统机器学习研究的 Python 包。统一领域数据、图表示、科研任务和训练器可以分别扩展。内置 MLP、GraphSAGE、Graph Transformer 和 GraphSAGE–GRU，并提供解析 AC 潮流校验、批量推理、模型内部激活和 Probe。

## 本机运行

在 Windows PowerShell 中从项目目录执行。脚本调用现有 Conda `power-ml` 解释器，并从项目内 `.gridml-deps` 加载锁定依赖。默认查找 `%USERPROFILE%\.conda\envs\power-ml\python.exe`，其他位置可设置 `GRIDML_POWER_ML_PYTHON`。

~~~powershell
Set-Location 'D:\Transformer_gnn_plt'
.\scripts\bootstrap-power-ml.ps1
.\scripts\power-ml.ps1 -m gridml environment
.\scripts\power-ml.ps1 -m pytest -q
.\scripts\power-ml.ps1 -m gridml demo --workspace .workspace/my-run --epochs 16
~~~

GPU 可通过 `demo --device cuda` 使用。独立实验配置可设置 `device: cuda`、`amp: true` 和 `deterministic: false`。目前验证的锁为 Windows x64、PyTorch 2.14.1+cu126。项目使用 `uv.lock` 管理传递依赖与哈希。`pyproject.toml` 描述 Python 包、顶层依赖和构建方式。

## 使用自己的数据

~~~powershell
$gridmlWorkspace = 'D:\Transformer_gnn_plt\.workspace\my-run'
$datasetVersion = .\scripts\power-ml.ps1 -m gridml ingest --workspace $gridmlWorkspace 'D:\data\my-grid.json'
.\scripts\power-ml.ps1 -m gridml inspect --workspace $gridmlWorkspace $datasetVersion
.\scripts\power-ml.ps1 -m gridml run --workspace $gridmlWorkspace --dataset $datasetVersion --config .\configs\power-flow.yaml --run-id pf-01
~~~

`ingest` 支持规范 JSON、带 `sample_json` 列的 CSV/NPZ/HDF5/Parquet、MATPOWER v2 数字矩阵 `.m` 及 `mpc` 结构 `.mat`。MATPOWER/PGLib 入口用 `--adapter matpower --frequency 60` 指明频率。`.m` 仅解析数值矩阵。AC 潮流训练需要另行提供收敛解，输入映射和求解结果在 Adapter 的 `from_mapping(..., result=..., result_source=...)` 中分别传入。普通外部表格可实现 `DataAdapter.load(path)`，输出带单位和设备 ID 的 `Sample`。

同一实验可增加 `epochs` 并用 `run --resume --run-id pf-01` 从 `last.pt` 继续。模型比较使用 `compare --models mlp graphsage --seeds 11 23 37`，同一比较共享固定划分。各候选只在验证集选择架构和训练种子，只有选中的检查点进入测试集。报告中的区间描述同一验证队列上的训练种子变动。以下命令对未标注样本执行批量推理。

~~~powershell
.\scripts\power-ml.ps1 -m gridml predict --workspace $gridmlWorkspace --dataset $unlabeledVersion --checkpoint "$gridmlWorkspace\experiments\pf-01\best.pt" --output "$gridmlWorkspace\unlabeled-predictions.json"
~~~

配置、权重、预测和验证记录位于实验工作区，源码仓库忽略默认 `.workspace`。构建包可运行 `.\scripts\power-ml.ps1 -m hatchling build -t wheel`。wheel 提供 `gridml` CLI 与 `python -m gridml`。

## 文档与验收范围

- [架构](docs/ARCHITECTURE.md)、[领域数据](docs/DATA_SCHEMA.md)、[模型 API](docs/MODEL_API.md)、[任务 API](docs/TASK_API.md)、[训练 API](docs/TRAINING_API.md)
- [实验设计](docs/EXPERIMENT_DESIGN.md)、[物理验证](docs/PHYSICS_VALIDATION.md)、[可解释性](docs/INTERPRETABILITY_DESIGN.md)
- [当前状态](docs/STATUS.md)、[六项科研任务使用指南](docs/RESEARCH_WORKFLOWS.md)、[第三轮有效性验收](docs/RESEARCH_VALIDITY_REPAIR_ROUND3.md)、[第二轮正确性验收](docs/RESEARCH_VALIDITY_REPAIR_ROUND2.md)、[首轮验收](docs/RESEARCH_ACCEPTANCE.md)

内置验收使用解析两母线潮流和离线合成线路/时序数据。模型预测的误差和物理检查独立记录。现实数据下的训练泛化、工业规模性能、外部求解器交叉运行和高级解释性分析需要分项验证。

## 新增科研工作流

在原有六个任务基础上新增 `edge_gnn`、`event_temporal` 和 `hetero`。可直接使用 `configs/power-flow-edge-gnn.yaml`、`configs/cascade-event-temporal.yaml`、`configs/power-flow-hetero.yaml` 训练。可微 AC 残差和内部表征分析有独立的 `configs/power-flow-physics.yaml` 和 `configs/transformer-power-flow-probes.yaml`。

AC-CFM 原始场景通过 `ingest --adapter ac-cfm --frequency 60` 导入。`configs/power-flow-research.yaml` 使用多阶段配对、物理特征和工况隔离，`configs/cascade-research.yaml` 在 Episode 划分后构造日志步窗口并报告去重事件。通过 `research-labels` 从已验证试验构造易感性和关键性标签。详见 [AC-CFM 接入](docs/AC_CFM_ADAPTER.md)、[任务支持范围](docs/TASK_API.md) 和 [实验用法](docs/RESEARCH_WORKFLOWS.md)。

从 AC-CFM 修订 5 的冻结控制组与处理组生成线路关键性标签，见 [受控试验导入与判据](docs/AC_CFM_ADAPTER.md)。
