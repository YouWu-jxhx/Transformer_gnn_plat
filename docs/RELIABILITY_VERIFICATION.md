# 科研可靠性修复与验收

基线为 `c2f87cb`。原测试先在 `power-ml` 跑通。本轮按数据入口、任务、划分、表示、模型、物理校验、导出及文档的调用顺序复核。依赖声明和锁文件沿用原版。AC-CFM 原始项目及导出以只读方式核验。

| 核查项 | 原问题 | 修复与代码 | 验证 |
| --- | --- | --- | --- |
| AC-CFM 潮流输入、监督 | 轨迹内 PF 求解与主要读取 `snapshot` 的训练接口断开 | `task_inputs.py`、`accfm_states.py`、`domain.py` 配对求解前记录与同谱系成功返回。VG 来自实际机组输入。数据审计分列监督、仅物理、不可用 | 测试覆盖错放结果、失败求解、预置状态和仅物理标签。16 个真实样本全部找到配对 |
| AC-CFM 故障和级联 | 未知保护动作、待审账本和不完整日志可能污染负例 | `tasks.py`、`experiment_data.py` 基于来源执行准入。显式允许较低质量时仍遮蔽未知负例 | 质量拒绝和正例保留单测。真实训练与推理 |
| 时间轴 | 通用故障任务没有日志步窗口 | `domain.py`、`tasks.py`、`event_inputs.py` 分离秒和整数日志步。推理导出分别使用各自字段 | 轴不匹配、非整数、未来事件排除测试 |
| 动态母线、支路和事件特征 | 时序帧缺少净注入、变化量和线路潮流。事件表示缺少保护类型与数值 | `representations.py`、`models.py`、`event_inputs.py` 加入有掩码的值和时间轴编码 | 已核对特征值、缺失 Mask 及控制变量改变导致的模型响应 |
| 滑动窗口 | 只训练每条轨迹的第一个窗口 | `experiment_data.py`、`contracts.py`、`inference.py` 在分组后滑动，保留历史与目标坐标，并遮蔽短尾和后续不在役设备 | 重叠窗口隔离、窗口去重、时间坐标和监督掩码测试 |
| 数据质量 | 在已有记录中计数，缺少应观测库存分母 | `coverage.py`、`dataset_audit.py`、`data.py`、`cli.py` 计量覆盖率及停运、缺席、未观测 | 覆盖率和状态单测。实际数据、窗口阈值和样本排除原因写入报告 |
| AC 物理输入 | 图输入、验证与损失推导注入的规则不同 | `operating.py`、`physics_loss.py`、`physics.py` 共享计划 P/Q、负荷和状态解析。离线预测值在复数计算前遮蔽 | 共享注入测试、独立两母线和六母线 MATPOWER 核验 |
| Probe、干预与兼容性 | 重叠历史导致同一帧的不同窗口激活可能被 CKA 覆盖 | `interpretability.py` 保留窗口身份，实验恢复验证标签与布局兼容性 | 已保留 Probe 训练测试隔离、激活对齐、干预实体和清理测试。已读取原版 EventTemporal 权重 |
| 端到端与文档 | 基线实测与原型验收混杂 | 新增 AC-CFM 配方，修订 README、任务、架构、物理和数据文档。历史报告标注对应版本 | 重新跑原六任务、CUDA 配方、真实潮流及滑动级联 |

## 实际测试

运行环境为 Windows、Python 3.11.18、PyTorch 2.14.1+cu126、PyG 2.8.1、RTX 4060 Laptop。测试按本机配置启用真实导出集成用例。

| 类别 | 结果 |
| --- | --- |
| 基线 `pytest -q` | 43 通过，0 失败 |
| 完整 `pytest -vv` | 51 通过，0 失败，0 跳过。一个上游 TorchScript 弃用提示 |
| 合成与解析端到端 | CPU 原六任务完成。CUDA 的五条科研配方训练、权重和推理检查通过 |
| 专业物理基准 | MATPOWER 8.1 两母线独立对照和新生成的六母线参考通过 |
| 真实 AC-CFM | 上游按冻结计划核验 16 个已存在场景，GridML 完成两条研究链与推理抽查 |
| 代码与工程 | Ruff 检查、格式、依赖锁、wheel 构建通过。29 个模块无本地导入环，15 个配置均可解析，18 份 Markdown 的 25 个本地链接均有效 |

~~~powershell
$env:GRIDML_ACCFM_ROOT = 'D:\ac-cfm-platform'
.\scripts\power-ml.ps1 -m pytest -vv
.\scripts\power-ml.ps1 -m gridml demo --workspace .workspace/p2-verification/demo-final --epochs 8 --count 32
.\scripts\power-ml.ps1 scripts/run_research_smoke.py --workspace .workspace/p2-verification/cuda-final --device cuda --epochs 3
.\scripts\power-ml.ps1 -m ruff check src tests scripts
.\scripts\power-ml.ps1 -m ruff format --check src tests scripts
uv lock --check --python "$env:USERPROFILE\.conda\envs\power-ml\python.exe"
.\scripts\power-ml.ps1 -m hatchling build -t wheel
~~~

独立物理参考通过 `scripts/check_matpower_reference.py` 和 `scripts/check_matpower_network.py` 分别生成。两个脚本参数为 `--matlab`、`--matpower` 和 `--output`。六母线的小型测试数据由后者生成，保存在 `tests/fixtures/matpower-network.json`，普通回归可直接使用该参考。

真实数据从上游 `runs/final-quality-20261126-long-r2/group-1-pilot-traced` 按名称取前 16 个场景。运行上游 `read_run.py --require-plan` 后，通过 `gridml ingest --adapter ac-cfm --frequency 60` 导入，数据指纹为 `04a6a39da04a75c047421c5a4f3882df80fc86753078545f07ece2bde22b9970`。同一指纹使用 `configs/power-flow-accfm.yaml` 和 `configs/cascade-accfm-sliding.yaml` 分别训练、验证、测试。示例见 [AC-CFM 数据接入](AC_CFM_ADAPTER.md)。

## 真实试验结果与剩余边界

- 潮流训练通过 10/3/3 个训练、验证、测试场景的配对与划分。测试电压幅值 MAE 为 0.05927 p.u.。3 个测试场景均未通过全部物理容差。
- 级联按初始故障隔离 10/3/3 个 Episode，得到 33/48/7 个窗口。测试有 11,374 个有效线路–日志步标签，其中 1 个正例。AP 为 0.000101，F1 为 0。较长的轨迹能贡献更多窗口，指标不能视为独立事件层面的估计。
- 分别抽查 3,500 行潮流和级联输出，线路和母线 ID 贯穿输入、掩码、目标及预测。另从 `c2f87cb` 的 EventTemporal 最优权重恢复 352 行预测。
- 覆盖范围是同一 IEEE 118 母线基准和冻结运行场景。日志序号无物理秒标定。需要更多不同网架、工况、初始扰动及可信正例来验证泛化。真实故障识别、易感性和条件后果仍需外部测量或独立标签协议。
- AC-CFM 分岛后的局部 PF 快照不会当作全网潮流标签。逐机组和线路反事实实验、路径级因果分析及工业规模实验留给专门研究。

本地证据在 `.workspace/p2-verification/`，包括 `baseline.txt`、`tests-final.txt`、`demo-final.txt`、`cuda-final.txt`、`real-final.txt`、`inference-proof.json`、`repository-audit.txt`、`matpower-reference/comparison.json` 和 `ac-final/experiments/`。
