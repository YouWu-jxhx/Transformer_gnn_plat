# GridML 第二轮科研正确性审查与修复

## A. 修改前核查

2026-11-28 核对本地 `D:\Transformer_gnn_plt`。本地 `main` 与 GitHub `main` 均为 `e4817f04c5c240482daedf36131fc2917415ffd5`，工作区干净。在本地 `fix/research-validity-round2` 实施。验证使用既有 Conda `power-ml`、AC-CFM 归档、MATLAB 与 MATPOWER 8.1。

| 问题 | 判定 | 修改前原因及科研影响 |
| --- | --- | --- |
| P0-1 暴露与覆盖 | 已确认 | `tasks.labels_for` 用默认在役状态判定暴露。AC-CFM 明确记录局部 `observed_devices`；缺少的设备仍会产生负例。易感性有独立且更严的实现。 |
| P0-2 事件窗口 | 已确认 | 非均匀时间轴最后一帧越过评价窗即可通过存在性检查，随后空帧列表可被 `all` 接受为完整暴露。 |
| P1-1 PF 标准化 | 部分成立 | 显式 `pf_objective` 已拟合训练尺度。旧配置与 physics-only 路径的基本角度和损失规则不统一。 |
| P1-2 PF 阶段和机组 | 已确认 | 现有配对检查未比对输入与结果的有效母线模式。阶段 `PG/QG` 数值均进入机组特征，忽略 Slack 和 PV 的未知量。 |
| P1-3 故障后输入 | 已确认 | `fault_input_view` 只更新开关状态和时间。未经求解的 `after_initial` 帧不能证明实际故障后潮流。 |
| P1-4 关键性 | 已确认 | 匹配种子、运行条件、已登记动作与终态，未比对干预前历史或核实干预后停运。外部非负标签可以绕过配对。 |
| P1-5 模型选择 | 已确认 | `compare_runs` 为每个候选运行并汇总测试集成绩。种子间估计与独立样本不确定性未清晰区分。 |
| P1-6 测量预处理 | 部分成立 | 测量质量、年龄和单位匹配已存在。均值尺度及周期角缺失。旧异构路径经检查确实为每个类型追加两列，不能按仅母线具有观测的假设删列。 |
| P2-1 阈值 | 已确认 | 级联有验证集阈值，故障预测仍只输出固定阈值分类指标。 |
| P2-2 去重 | 部分成立 | 已按事件标识或精确负时间区间去重。正例提前量取自区间终点，依赖性命名易误读。 |
| P2-3 易感性 | 部分成立 | 保存逐线路试验分母和 Wilson 区间，完整观测窗仍被终态标志无条件拦截。 |
| P2-4 事件类型 | 部分成立 | AC-CFM 保留规范化设备 ID 和原始动作名；通用编码可把未登记类型静默归并，未知类型范围偏窄。 |
| 物理方程与运行限值 | 部分成立 | 参考配对可以保留真实越限，但汇总可行率混合两组检查。默认示例同时惩罚运行越限，目的未声明。 |

## B. 实际修改

| 实现位置 | 类或函数 | 修改前后行为 |
| --- | --- | --- |
| `risk.py`、`tasks.py`、`experiment_data.py` | `BranchExposure`、`labels_for`、`prepare` | 三种轨迹标签共用暴露判定。线路及两端必须有观测并在役。正例需要在目标事件前已建立暴露，负例需要观测到窗尾、覆盖窗内记录且账本完整。日志步要求覆盖连续整数。秒级使用不均匀采样的真实时刻，不以固定帧数代替时间。空记录、缺失状态和未观测窗口维持未知。外部故障标签也必须与实际暴露和事件相互印证。 |
| `tasks.py`、`experiments.py`、`inference.py` | `PowerFlowTask`、`fit_pf_scales`、`run`、`infer` | 全部新 PF 配置使用训练集通道尺度与周期角误差。标幺功率、角度和物理残差继续使用原单位。模型头和旧检查点格式保持，目标协议或输入处理变化的旧训练不能作精确续训。 |
| `task_inputs.py`、`pf_stages.py`、`experiment_data.py` | `fixed_pf_modes`、`pf_exogenous_input`、`power_flow_stages`、`task_samples` | 配对排除在役母线类型转换。Slack 的 PG/QG 以及 PV 的 QG 从输入移出，仍可作为有观测证据的目标。PV 逐机组保留有功设定。指纹由清理后的物理输入计算，旧检查点按原输入合同推理。 |
| `task_inputs.py`、`representations.py`、`experiment_data.py` | `fault_input_frame`、`fault_input_view`、`static_graph`、`heterogeneous_graph` | 故障后的默认 `topology` 路径保留原语义。显式 `fault_post_input: solved` 在下一事件前选择同一故障后拓扑上的首个完整收敛状态。预测截止点是该观测自身时刻。图输入使用观测的注入、VM/VA、负荷、机组及并联设备状态。缺少合格观测时拒绝使用该模式。 |
| `research_labels.py`、`domain.py`、`tasks.py` | `paired_criticality`、`CriticalityEvidence`、`labels_for` | 干预前按时间坐标比较完整设备状态、电气载荷和事件。验证目标原先观测在役、受控动作唯一且身份与时刻相符、事后有明确停运记录。检查基线和其他受控或外生事件。正、零、负标签统一检查配对证据。 |
| `experiments.py`、`experiment_data.py`、`splits.py` | `compare_runs`、`run`、`prepare` | 架构按多个种子的平均验证损失选出，再从该架构选验证损失最低的检查点。最终只评价该检查点的 Test。区间描述共享验证队列上的训练种子波动。Episode、来源、物理输入指纹不可跨界。按初始故障的级联实验明确允许共享工况，供固定工况内研究，独立工况泛化需要按工况分组。 |
| `observations.py`、`representations.py`、`experiment_data.py` | `MeasurementStandardizer`、`Standardizer`、`measurement_slots` | 每种源和单位的特征槽独立使用训练有效观测拟合。角度使用周期均值与偏差，不确定度按相同尺度变换。原质量、掩码和新鲜度保持。单通道异构图的额外列已在各设备类型构造并验证。训练参数写入检查点，旧检查点继续使用原布局与原测量输入。 |
| `experiment_outputs.py`、`event_evaluation.py`、`experiments.py` | `choose_threshold`、`fault_operating_point`、`independent_opportunities` | 事件任务在测试前固定验证阈值。故障预测另报固定 0.5。级联按实际首次跳闸坐标算提前量，负例仍按精确区间去重，保留 Episode 及工况等分层。去重机会与独立试验样本分别解释。 |
| `research_labels.py`、`event_inputs.py`、`task_inputs.py` | `_horizon`、`aggregate_susceptibility`、`event_quality`、`index_history_events` | 易感性使用声明窗口状态和账本，终态标志不再成为必要条件。重复按物理试验设计与窗内证据核验，保留逐线路分母和 Wilson 区间。未登记事件类别和设备类型错配有显式质量信息，事件记录仍保留原始 ID 与源类别。 |
| `physics_loss.py`、`experiment_outputs.py`、`configs/power-flow-physics.yaml` | `ac_case_input`、`batch_residual_terms`、`physics_summary` | 方程与运行限值分别汇总。默认物理示例只加权方程。如果实验显式请求限值损失，只有对应限制经参考解确认满足才参与加罚。越限样本仍可用于学习原始物理分布。 |

Schema 1 仍可读取。关键性增加两个可选证据字段，旧标签需用原始可审计配对重新生成，原数据文件和实验不迁移、不覆盖。共享风险逻辑不引入依赖变动。历史记录的空观测范围需要原始数据支持才能重新标记。

## C. 测试结果

| 验收 | 实际结果 |
| --- | --- |
| 基线 | 修改前 70 项。70 通过，0 失败，0 跳过 |
| 最终全库 | `power-ml` 与本机 AC-CFM 路径。原有 70 项和新增 46 项全部执行，116 通过，0 失败，0 跳过。耗时 32.60 秒，只有既有 PyTorch TorchScript 弃用提示 |
| 新增用例 | 观测缺口、空跟踪、不均匀秒坐标、精确边界、断续日志、事件类型、外部标签一致性、易感性删失、验证阈值、真实事件提前量、PV/PQ 变化、机组设定值、训练尺度、故障后状态、受控历史、三类模型的单/多源测量以及方程与安全限值 |
| 端到端 | 原有六任务演示仍通过。新测量检查点完成训练、保存和批量推理。`power-flow-physics.yaml` 与 `power-flow-research.yaml` 分别在解析数据训练和推理，产生 27 与 33 行，且记录了训练目标尺度 |
| 兼容、静态检查与构建 | 实际加载 18 个 YAML 并创建各自模型。5 个旧格式 3 检查点均恢复并批量推理。Ruff check、Ruff format check、wheel 构建和 Git 空白检查均通过。依赖声明与锁文件没有变动 |
| 原有断言维护 | 比较测试保留共享划分及种子区间断言，并新增只有获选检查点具有测试指标的断言。去重测试增加实际事件坐标。原测试没有删除或跳过 |

## D. 真实数据结果

重新导入 `group-1-pilot-traced` 全部 23 个带签名场景。内容指纹为 `a4330139c21a428af37ec310ad6556fb5b112ca27f692faa7365dec0ec46891f`。留存路径为本地 `.workspace/research-validity-round2/accfm-final/audit.json`。

| 检查 | 最终实际结果 |
| --- | --- |
| 归档谱系 | 23 个场景、23 个独立 Episode、1 个独立运行工况。23 个场景均通过事件账本级准入。 |
| PF 阶段与物理 | 235 个输入候选、212 个有效配对、23 个未通过配对条件；没有因 PV/PQ 或 Slack 模式变化新增拒绝。清理非外生机组初值后，严格输入指纹从前次的 207 减到 178。212 组均通过有功和无功平衡。最大残差分别为 3.83×10⁻⁷ MW 和 9.80×10⁻⁷ Mvar，保持原 10⁻⁴ MW/Mvar 容差。105 组有电压越限、125 组有热限值违反、182 组有机组限值违反，均单列。 |
| PF 划分 | 真实数据运行 `power-flow-research.yaml` 及 `power-flow-accfm.yaml` 的准备阶段，均因不足三个独立分组而拒绝泛化训练。 |
| 故障后电气数据 | 23 个场景均能定位后续事件发生前的完整收敛 `ac_pf`。这验证原始日志中的输入提取。没有在单一运行工况上训练或宣称故障后模型具备泛化能力。 |
| 级联全量标签 | 163 个候选窗口，148 个存在至少一个可用标签，其余 15 个窗口无监督标签。96 个正例、190,329 个负例、173,391 个未知或删失标签。23 个 Episode 有可用标签，7 个有正例。这里的全量正负数是滑窗线路–时距标签。 |
| 级联实际留出 | 按初始故障分组，训练、验证、测试为 14/5/4 个 Episode，固定在同一归档工况。测试有 11,970 个负标签、5,886 个未知标签，去重后 9,394 个评价机会。无正例 Episode 或唯一跳闸，AP 与 ROC-AUC 均为 null。验证阈值约为 0.0001645。与首轮同一分区相比，1,288 个原先有效的测试负标签改为遮蔽。 |
| 外部独立求解 | MATLAB R2025a（25.1）及 MATPOWER 8.1。8 个两母线工况共 40 项检查通过。VM、VA、P、Q 最大误差依次为 6.93×10⁻¹⁴ p.u.、3.38×10⁻¹⁴ rad、1.58×10⁻¹¹ MW 和 3.51×10⁻¹¹ Mvar。六母线多设备参考重新生成，和存量夹具字节一致。 |

~~~powershell
$env:GRIDML_ACCFM_ROOT = 'D:\ac-cfm-platform'
.\scripts\power-ml.ps1 -m pytest -q
.\scripts\power-ml.ps1 scripts/audit_accfm_research.py --archive 'D:\ac-cfm-platform\runs\final-quality-20261126-long-r2\group-1-pilot-traced' --workspace .workspace/round2-reproduction --frequency 60 --cascade-epochs 2
.\scripts\power-ml.ps1 scripts/check_matpower_reference.py --matlab (Get-Command matlab).Source --matpower 'D:\matpower8.1' --output .workspace/round2-matpower-two
.\scripts\power-ml.ps1 scripts/check_matpower_network.py --matlab (Get-Command matlab).Source --matpower 'D:\matpower8.1' --output .workspace/round2-matpower-network
~~~

## E. 结论边界与剩余工作

- **尚未实现**。PV/PQ 等模式转换的联合预测、完整级联多结果和递归求解仍不属于当前监督目标。没有另增模型。
- **已实现但缺少真实验证**。多源测量标准化、易感性和受控配对均有构造回归。故障后收敛输入已在真实归档提取，配套预测泛化和现场轨迹尚待验证。
- **需要独立工况与事件**。当前归档可检查格式、物理方程与事件流程。潮流泛化、级联分类、跨网架及真实时钟结论需要独立运行工况、覆盖和事件。一个 Episode 内的重叠窗口和同一测试队列的多个种子不能用作独立抽样。
- **需要现场测量和受控干预**。故障识别要有同步 PMU/SCADA 和独立标签；易感性要有预注册暴露试验和可审计分母；关键性要有匹配基线与干预前共同历史、同窗口终态。
- **需要进一步研究**。Probe 与 CKA 支持表征可解码性和相似性，基础替换干预支持给定网络与样本的干预响应。物理因果机制需有额外识别假设和外部证据。
- Wilson 区间按声明分布下的独立合格试验二项模型计算。共同原因、多线路依赖和同工况重复会限制解释。当前日志步和样本量不能支撑新置信区间或场站现场结论。

## F. 最终成熟度评价

| 领域 | 实测成熟程度 |
| --- | --- |
| 工程可靠性 | 现有入口、配置、端到端验收、检查点和构建可复现。有完整回归覆盖，故障原因进入报告。 |
| 数据和标签正确性 | 三任务暴露口径一致，未知保持掩码。真实数据缺少覆盖会降低可用样本数，外部轨迹仍依赖采集协议。 |
| PF 物理建模 | 固定母线模式的正序交流方程已由独立求解核验。可观察运行越限，当前目标无需覆写求解真值。动态类型切换未建模。 |
| 级联故障预测 | 真实日志步数据链路已验证。测试缺正例，模型判别力无结论。 |
| 故障预测和识别 | 拓扑和收敛电气输入、独立阈值及测量预处理已通过软件测试。现场数据与独立时标尚缺。 |
| 易感性和关键性 | 小型实验的分母和配对判定可复现。真实重复和干预设计尚待验证。 |
| 实验划分与评价 | 隔离检查可执行，比较只由验证集选择，测试集评价所选模型。固定工况内初始故障留出有明确标识。 |
| 模型和 Checkpoint | 旧格式加载与实际批量推理兼容。目标或预处理语义变化会拒绝跨合同续训。 |
| 长期维护 | 共用暴露逻辑和现有架构，保留测试、数据和版本记录，后续扩展有明确的协议和证据要求。 |
