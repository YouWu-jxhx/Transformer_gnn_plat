# GridML 科研实验使用指南

在项目目录使用现有的 Windows Conda `power-ml`。依赖由原有锁文件管理。

~~~powershell
$study = '.workspace/my-study'
$version = .\scripts\power-ml.ps1 -m gridml ingest --workspace $study --adapter ac-cfm --frequency 60 'D:\data\scenario_000001' 'D:\data\scenario_000002'
.\scripts\power-ml.ps1 -m gridml inspect --workspace $study $version
.\scripts\power-ml.ps1 -m gridml run --workspace $study --dataset $version --config .\configs\cascade-research.yaml --run-id cascade-01
~~~

示例路径需要替换；上面两条场景命令只演示导入参数。训练需要符合配置的三个独立分组和有效标签。固定研究纳入规则、数据版本、划分种子及主指标，再运行训练。训练和架构选择来自验证分区，选中的检查点进入测试集。不同种子是在同一验证队列上的训练重复。训练结果位于 `$study/experiments/<run-id>`，包括 `experiment.json`、`training.json`、`predictions.json`、`best.pt`、`last.pt`，潮流另有 `physics.json`。批量推理使用 `predict` 与 `best.pt`，标签允许缺失。

| 研究任务 | 配置与必需数据 | 输出及验收 | 结论边界 |
| --- | --- | --- | --- |
| 潮流预测 | [power-flow-research.yaml](../configs/power-flow-research.yaml)。至少三个独立的预故障运行工况。使用在役库存、外生设定值和逐阶段配对收敛的求解返回。MATPOWER 的输入和参考解可通过 `MatpowerAdapter.from_mapping(..., result=..., result_source=...)` 配对后保存为规范数据 | VM、VA、双端 P/Q、机组 PG/QG，以及从额定值和双端潮流导出的负载率。使用逐通道误差、独立 Solver 比较和物理约束报告 | 正序稳态代理使用已给定的母线模式；实际 PV/PQ 切换、控制选择、OPF 与可行性需要独立求解器 |
| 故障预测 | [fault-prediction.yaml](../configs/fault-prediction.yaml)。明确截止点、物理时间或日志坐标及后续完整故障账本。新实验显式设置 `fault_context` | 支路在指定时窗内的跳闸概率及 AP、ROC-AUC、F1、Brier、ECE | 秒级和日志步结果分别解释。预故障用初始扰动前的状态、排除初始强制跳闸；后故障的默认 `fault_post_input: topology` 使用 `after_initial` 拓扑。设 `fault_post_input: solved` 时，截止点改为下一事件前首个完整、收敛且拓扑一致的观测，缺失时剔除该样本。模型不按未输入的未来初始故障 ID 条件化 |
| 故障识别 | [fault-identification-multichannel.yaml](../configs/fault-identification-multichannel.yaml)。明确秒级截止点、传感器来源、变量、单位、新鲜度以及独立故障参考。原单通道配置仍可读取 | 支路故障概率。每个通道按物理设备携带最近记录的值、有效性、存在性、异常标志、年龄和不确定度 | 已检验合成 PMU/SCADA 合同；实测覆盖、单位换算和对时需由采集方验证 |
| 线路易感性 | [susceptibility.yaml](../configs/susceptibility.yaml)。在声明的扰动分布下提供完整、可追踪、重复试验。按前置物理运行条件聚合 | 每条线的失效次数、真实暴露分母和 Wilson 95% 区间。监督损失按逐线路分母加权，报告概率误差和排序 | 覆盖未知、非目标失电或原始故障线路不会进入分母。聚合后的单一工况不足以训练验证测试切分 |
| 线路关键性 | [criticality.yaml](../configs/criticality.yaml)。提供同一运行工况、初始扰动、随机种子与共同终止窗口的基线和受控停线配对 | 终态失负荷比例差或已记录的级联规模差。允许有符号差值，按网架、条件和同一基线报告 Spearman、NDCG@5 | 筛选需要真实可追踪的受控动作。单工况可制作标签，泛化评估需要独立条件。跨网架评估可用网络结构分组 |
| 级联预测 | [cascade-research.yaml](../configs/cascade-research.yaml)。需要 Episode、完整事件账本和截止点前的历史帧。按初始故障或 Episode 分组后再构造滑窗 | 多预测步线路跳闸概率。报告验证集阈值、逐阶段、Episode、网架、工况、初始故障和去重事件指标，以及恒负与训练频率基线 | 直接多步预测。同一事件的滑窗观测相关，去重结果也以同条件下的 Episode 为上下文。完整多后果标签及自回归仿真尚待研究数据和协议 |

### 潮流报告与独立求解器

`pf_mode: stages` 按每条实际求解输入构造样本，并保留来源、父 Episode、阶段、代数、局部深度、父节点、输入坐标和结果坐标。只接受可以验证边界的完整在役分岛或全网。没有标注的合规前置状态仍可推理。独立的 Episode、数据来源、工况和相同物理输入组成不可分割的组。分组不足会拒绝训练。

`physical_features: true` 启用附加物理通道。需要逐机组输出时在异构模型中启用 `pf_objective.generators`。可用 `pf_objective.channel_weights` 配置如 `voltage.va_rad` 的损失权重。所有 PF 配置都在训练分区拟合目标尺度，角误差按周期折返。固定母线模式的输入使用外生设定值，Slack 平衡出力与 PV 无功由求解或模型给出。分项汇总编号包含通过、失败、不适用或未评估。传入 `gridml.experiments.run(..., solver=...)` 可使用独立 Solver，逐设备、逐通道比较使用 p.u.、rad、MW、Mvar 各自的阈值。解析参考及外部 MATPOWER 命令见验收记录。

### 构造统计与受控干预标签

~~~powershell
$labels = .\scripts\power-ml.ps1 -m gridml research-labels --workspace $study --dataset $version --kind susceptibility --protocol .\susceptibility-protocol.json
.\scripts\power-ml.ps1 -m gridml run --workspace $study --dataset $labels --config .\configs\susceptibility.yaml --run-id exposure-01
~~~

易感性协议 JSON 例如 `{"id":"study-A","distribution":"pre-registered N-1 sampling","axis":"journal_step","window":40}`。要求有共同、受观测的评价终点；试验名或重命名导出不会增加样本数。该命令输出新数据版本，清单记录父数据版本、原始来源、协议和排除计数。

关键性使用 `--kind criticality`。协议文件包含 `protocol` 对象（`id`、`axis`、`horizon`、`outcome`）和 `pairs` 列表。每对需要 `baseline_id`、`intervention_id`、`branch_id`、`intervention_source`、`intervention_offset`。终态必须落在预声明终止坐标。被控线路在干预前需在役，干预组日志须记录匹配动作并有后续明确停运证据。使用 `source_kind: controlled_intervention` 标明控制。基线不得包含受控动作，两组干预前全部已知物理状态、事件和时间须对齐。NDCG 的组内有符号相关性整体平移为非负再计算；Spearman 仍依据组内秩。训练关键性时按网架或工况分组。

### 级联时间及解释实验

观察截止点为历史窗口最后一帧。第 `k` 步标签对应相邻目标帧间的左开右闭间隔，线路与端点母线均需有观测。正例使用实际事件及事件前暴露，负例还要求无未观测的窗内状态和明确记录的窗尾。起点已停运、事件账本不可靠和未完整暴露的负例被遮蔽。`journal_step` 是账本顺序。秒级、负荷切除、失电和分岛预测需另有对应标签和评价。设置 `pos_weight` 或 `focal_gamma` 可改变训练损失；数据支持计数维持原始口径。测试报告以 `cascade_evaluation` 中阈值、覆盖数与去重指标为准，通用 `test_metrics` 保留固定 0.5 阈值的兼容诊断。

`temporal_spatial` 可比较 GraphSAGE 和 GINE。按需为各物理特征设置 `feature_coverage`，例如 `{generator_output: 0.8, load_demand: 0.9, device_state: 0.9}`。时间窗覆盖率在训练和推理使用同一规则；测试时可以区分因为质量淘汰的样本。拓扑策略 `topology` 按在运多重图，`installed_structure` 按含停运线路的设备网架。拓扑结构签名对重编号不变，保留并联线路；签名相同的结构保守留在同组。设备映射和电气条件仍单独记录。

Probe 使用训练样本拟合和标准化，验证集使用 Brier 或 RMSE 选择宽度，仅所选候选产生测试分数。权重、验证激活、训练/测试激活和 CKA 分开存储。设备或时间对齐失败会拒绝 Probe/Paired Intervention。报告支持可解码性和已声明的激活替换效应，实际电网因果规律需另外验证。

### 审计后的研究准入

- 级联研究配置要求训练、验证和测试各自至少有两个正例物理场景及两个负例物理场景。由 `min_event_class_groups` 配置，在划分、窗口过滤和遮蔽之后核对。日志窗口和重复导出共享场景，统计用独立物理来源组。已有单工况试跑继续可用于检查归档和覆盖。
- 可在同一时序配置下使用 `compare --models event_temporal:graphsage event_temporal:transformer --seeds 11 23 37`。两模型共享历史窗、线路额定值和事件输入。空间编码不同，二者时间模块均为 GRU。`temporal_branch_ratings` 传入标幺额定值与已知掩码。
- 外部负例需要 `trajectory.event_coverage`，包括起止坐标、可选支路范围和秒级轨迹的 `max_observation_gap_s`。例如 `{"start": 0, "end": 2, "max_observation_gap_s": 0.25}` 声明完整事件账本及观测间隔上限，端点状态仍要通过风险检查。已核对完整来源的 AC-CFM 观测自动生成日志坐标覆盖。
- AC-CFM 的确定性物理试验以工况、故障及实际模型与求解规则去重。路径、图命名种子和快照策略可追踪。相同物理输入却有不同证据时中止聚合。同一工况混用不同物理规则须另立协议。
- `configs/criticality-research.yaml` 使用配对标签保存的干预前状态、初始动作和干预坐标。固定同一基线和干预偏移制作一组排序样本。按物理工况留出。原生 AC-CFM 当前导出初始事故和自然级联，受控事故后干预数据仍需由执行干预的仿真器提供。
