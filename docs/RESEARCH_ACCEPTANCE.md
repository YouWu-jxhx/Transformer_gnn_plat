# GridML 研究修复与验收

2026-11-28，起点为 GitHub `main` 的 `91ca77a12d7542bf9afa2ec5f6e50bd9ac0caf81`。入口审查见 [现状核对](RESEARCH_GAP_AUDIT.md)。所有本机验证使用 Windows Conda `power-ml`。保留了原有数据、实验记录、项目分层、锁文件和检查点格式。

## 问题修复与验收

| 问题与原限制 | 修改位置 | 能力及已做的验收 | 剩余条件 |
| --- | --- | --- | --- |
| 第一个全网 PF 返回限制了后续阶段；同工况可跨分区 | `pf_stages.py`、`experiment_data.py`、`splits.py` | 核对潮流输入和返回的阶段谱系、收敛、负荷、在役状态、岛边界、逐帧并联 G/B 和观测范围。追踪每对来源。同 Episode、物理输入相同或同工况的 AC-CFM 样本在同一分区。已测试失败跳过、状态和负荷变化拒绝、跨岛线路、传递式防泄漏及无结果推理 | 一个运行工况只能支持数据配对核验 |
| 同构图欠缺电压限值、额定值、并联导纳、机组约束 | `domain.py`、`accfm_states.py`、`adapters.py`、`representations.py`、`models.py` | 研究布局的母线加入电压约束、并联导纳及机组聚合；每条支路和额定值掩码单独保留。异构图保持逐机组及 VG、负荷、Shunt、变压器和并联线路。测试改变容量、母线限值、发电约束、测量量和设备状态后的图与端到端训练 | 需要保留同母线各机组参数和预测出力的研究应使用异构布局 |
| 目标尺度不平衡，角误差会跳变，负载率独立输出 | `tasks.py`、`training.py`、`physics_loss.py`、`inference.py` | 训练分区拟合按通道尺度和权重，检验跨周期角损失、正电压、最大双端视在功率负载率、逐机组头与出力限制梯度。推理从同一配置与尺度的检查点恢复 | 参考机组值缺失时使用掩码；PQ/PV/Slack 切换及 OPF 需要求解器和独立数据 |
| 检查不全可能被算作物理通过，不同单位的外部对照混用容差 | `physics.py`、`experiment_outputs.py`、`scripts/check_matpower_reference.py` | 核对 P/Q、参考角、参考岛、电压设定和界限、双端潮流、热限值、负载率、机组限制与数值有效域。分开计数未评估或不适用。独立 Solver 分单位提供逐设备误差。解析和 MATPOWER 多拓扑基准含有应通过的平衡条件和应失败的运行界限 | 收敛解仍可能违反运行限值。物理验证和数据拟合精度分别判定 |
| 级联预测只提供滑窗总分，单工况少正例 | `tasks.py`、`event_evaluation.py`、`experiment_outputs.py`、`experiments.py` | 遮蔽失去暴露的负例及未知日志；支持正例权重和 Focal。验证分区选择阈值，测试报告阶段、Episode、网架、运行工况、扰动、去重物理事件、恒负和训练频率。测试了阈值隔离和重复事件压缩 | 当前目标为直接多步支路跳闸。完整后果或自回归仿真需要其各自数据与验证 |
| 故障识别模型只消费一种静态测量 | `observations.py`、`experiment_data.py`、`representations.py` | 母线/线路多变量、单位和源匹配、可选回看、新鲜度、异常、覆盖门槛和不确定度；合成验证未来读数丢弃、过期遮蔽、异常与缺失分开、同构与异构预测 | 尚无质量合格的现场 PMU/SCADA 和对应独立标签 |
| 易感性预给概率且分母与模型脱节 | `research_labels.py`、`domain.py`、`contracts.py`、`cli.py` | 保守条件下建立暴露计数、重复判定、Wilson 区间、分母加权以及版本化导出。构造算例校核重复、删失、概率和区间 | 需要预注册扰动分布、同窗独立重复和可审计覆盖 |
| 关键性未证实可比干预，异质网架混合排序 | `research_labels.py`、`event_evaluation.py`、`metrics.py` | 核对共享初始扰动、工况/设备、种子、结束范围、干预位置和类型。测试拒绝错配并核对有符号物理差值及组内排名 | 需要同协议下的受控停线以及独立运行条件。通用 AC-CFM 保护动作不提供受控干预证据 |
| 时序消息传递只用 GraphSAGE、同母线设备事件混合 | `models.py`、`event_inputs.py` | 可选择 GINE；保留逐事件源、原始 ID、坐标、设备关系并可编码设备内组位置和电气参数。测试同母线设备特征及输出维度 | 聚合仍按帧求和。不同账本时点和参数保留差异，同坐标事件顺序需要单独的顺序模型 |
| 动态覆盖只检查部分输入、故障预测混用截止点 | `coverage.py`、`task_inputs.py`、`experiment_data.py`、`inference.py` | 指定各动态变量最低覆盖率，报告计划相同范围内的可用数据。显式区分预扰动风险与已知初始扰动后的跳闸；测试不同截止点和非目标失电删失 | 秒级标签需要真实的可计量时标 |
| 多 Case ID 可代表同一网架，重编号会影响拆分 | `dataset_audit.py`、`splits.py` | 在运图、安装网架、稳定 ID 拓扑分开。并联重边和独立分量保留。测试线路断开、并联和母线重编号 | 结构签名对非同构碰撞保守合组。设备级迁移需明确映射；跨网架总体结论需多真实网架 |
| Probe 宽度在测试上逐个给分 | `probe_pipeline.py`、`interpretability.py` | Train 拟合，Validation 选复杂度，Test 只给所选候选输出一组成绩，验证激活另存。验证标准、测试 IDs、CKA 和既有配对干预均受回归覆盖 | 可解码性与模型干预效应并不直接提供物理机制证据 |

## 工程变更清单

- 新增实现 `pf_stages.py`、`event_evaluation.py`、`observations.py`、`research_labels.py`。新增三个研究配置、`scripts/audit_accfm_research.py`、四个验收测试文件、Windows Actions 回归及本轮三份文档。
- 修改领域与入口 `domain.py`、`accfm_states.py`、`adapters.py`、`data.py`、`dataset_audit.py`、`task_inputs.py`、`coverage.py`、`splits.py`、`cli.py`。新增字段为可选字段，文件结构和 Schema 1 版本号保持。
- 修改训练与表示 `contracts.py`、`representations.py`、`models.py`、`event_inputs.py`、`experiment_data.py`、`experiments.py`、`experiment_outputs.py`、`tasks.py`、`training.py`、`metrics.py`、`physics.py`、`physics_loss.py`、`inference.py`、`probe_pipeline.py`、`interpretability.py`。新的配置字段覆盖阶段 PF、物理输出、边感知编码、特征覆盖、类不平衡、测量通道和故障类型。报告新增每个课题可追溯的证据字段。
- 更新 `README.md`、`docs/STATUS.md`、`docs/DATA_SCHEMA.md`、`docs/TASK_API.md`、`docs/PHYSICS_VALIDATION.md` 及两母线外部验收脚本。无删除文件。

## 测试结果

| 验收范围 | 实测结果 |
| --- | --- |
| 修改前的全库回归 | 51 通过，0 失败，0 跳过 |
| 修改后的全库回归 | 70 通过，0 失败，0 跳过。原有 51 项及新增 19 项均执行，耗时约 112 秒。PyTorch 有 1 条 TorchScript 弃用提示 |
| 新增测试覆盖 | 阶段和分岛配对、状态变化、数据隔离、派生标量与周期损失、发电机物理梯度和端到端推理、删失和级联阈值、PMU/SCADA、暴露与配对协议、时序 GINE 与设备身份、Probe 验证选择、拓扑签名 |
| 独立求解 | 本机 MATPOWER 8.1 的 8 个两母线算例共 40 项检查通过。VM 最大偏差 6.93×10⁻¹⁴ p.u.，VA 3.38×10⁻¹⁴ rad，P 1.58×10⁻¹¹ MW，Q 3.51×10⁻¹¹ Mvar。六母线变比、移相、分岛、并联、停运与低额定值基准重新生成，结果与仓库夹具字节一致 |
| 旧数据与检查点 | 实际读取两套验证目录中的 Schema 1 数据和 5 个旧格式 3 权重，五个均能批量推理。覆盖边感知图、异构、事件时序及旧真实 AC-CFM 潮流和级联检查点 |
| 静态或工程检查 | 易感性及关键性 CLI 均实测生成并回读派生数据集。wheel 构建成功。Ruff 检查与格式通过。使用 `power-ml` 解释器验证 `uv.lock` 和 Windows CI 安装命令的试运行，原锁无改动。增设 Windows Actions，托管回归需等远端工作流完成 |
| 未运行的研究验证 | 含独立运行工况的真实潮流泛化、现场 PMU/SCADA、多真实网架、真实易感性与关键性实验、完整级联后果、自回归仿真、新布局 CUDA 验收 |

## 真实 AC-CFM 与结论边界

实际读取归档 `group-1-pilot-traced` 中全部 23 个带签名的场景，校验冻结计划、来源和场景文件。场景均可作为事件数据候选，不根据正例数量选择场景。最终规范数据版本为 `a4330139c21a428af37ec310ad6556fb5b112ca27f692faa7365dec0ec46891f`。

- 23 个场景只有 **1 个独立运行工况**。共提取 **212 组严格阶段配对和 207 个不同前置输入指纹**，包含 207 次普通求解和 5 次补救验证求解，覆盖日志所记录的第 1 至第 13 代。严格划分因不足三个独立组而停止，防止把同一工况拆成训练和测试。该归档未提供单独标注收敛的故障前第 0 代 PF 配对。
- 在保持 10⁻⁴ Mvar 无功标准时，快照并联电纳修正使两组异常的无功平衡残差从 21.43、44.94 Mvar 降至 2.81×10⁻¹¹、4.86×10⁻¹² Mvar。212 组均通过 P、Q、参考岛和相角检查。运行限值仍有 105 组电压、125 组热限值、182 组机组限制违反，反映收敛状态与运行约束的独立性。
- 级联实测使用 14/5/4 个训练、验证、测试 Episode，按初始故障分组，训练两轮。验证集阈值约为 0.0003653。测试含 13,258 个有效线路–时间标签和 4,598 个遮蔽标签，去重后有 10,314 个评价机会、**0 个正例 Episode、0 个唯一跳闸事件**。AP 和 ROC-AUC 因此无定义，报告标记正例证据不足。滑窗标签量不代表独立样本量；很小的 Brier 误差在全负测试集上不能支持分类结论。

| 任务 | 工程与测试数据 | 标签与模型 | 独立评价及当前研究边界 |
| --- | --- | --- | --- |
| 潮流预测 | 解析/独立 MATPOWER 校验和真实 AC-CFM 阶段配对 | 严格配对，输出电压、线流、负载率和可选机组功率 | 真档案不足以训练隔离的泛化试验。需多个独立工况/网架，逐通道和物理可行性分别评价 |
| 故障预测 | 构造例检验前后扰动截止点；真实归档含账本事件 | 窗口内新增显式跳闸，未知和失去暴露部分遮蔽 | 需要事先声明的真实前/后故障对照设计和充分正例。现场秒级预测需有物理时标 |
| 故障识别 | 合成多变量测量与独立合成故障参考 | 测量截止点、质量/时标/未知掩码可追踪 | 实测 PMU/SCADA 端到端尚未执行 |
| 线路易感性 | 人工已知试验计数、区间和加权验证 | 要求共同评价窗和可核查有效暴露 | 缺少支持概率估计的重复、有覆盖、同分布真实试验 |
| 线路关键性 | 构造已知干预配对和排名 | 受控动作、共同前况与终态后果差 | 尚无已核验的真实配对。需在后果范围一致的情况下保留匹配基线 |
| 级联预测 | 合成验收及真实 AC-CFM 日志步训练评估 | 带删失的多步线路跳闸，直接预测 | 可检查软件和数据路径。真实分类能力需跨时段/网架和更多独立正例，不能用重叠窗口提供替代证据 |

## 兼容与复现

旧 Schema 1 数据可以按原数据摘要读取，不需要迁移。新的字段须重新导入原 AC-CFM/MATPOWER 数据才能从原始设备行补齐。导入产生新版本，保留旧文件以便回读。启用新特征、机组头或边感知时空布局需要重新训练。旧格式 3 `best.pt` 依据原配置推理。源变更后的续训仍要求相同数据、配置、预处理及划分；级联、故障风险和易感性检查点保存训练目标协议版本。旧权重可用于推理，协议不一致时续训会明确拒绝，该实验应由原提交恢复或在新目录创建。新检查点恢复由回归测试验证。

~~~powershell
$env:GRIDML_ACCFM_ROOT = 'D:\ac-cfm-platform'
.\scripts\power-ml.ps1 -m pytest -q
.\scripts\power-ml.ps1 scripts/audit_accfm_research.py --archive 'D:\ac-cfm-platform\runs\final-quality-20261126-long-r2\group-1-pilot-traced' --workspace .workspace/your-real-audit --frequency 60 --cascade-epochs 2
.\scripts\power-ml.ps1 scripts/check_matpower_reference.py --matlab (Get-Command matlab).Source --matpower 'D:\matpower8.1' --output .workspace/your-matpower-two
.\scripts\power-ml.ps1 scripts/check_matpower_network.py --matlab (Get-Command matlab).Source --matpower 'D:\matpower8.1' --output .workspace/your-matpower-network
~~~

[六项任务的配置、输入、输出与验收用法](RESEARCH_WORKFLOWS.md)
