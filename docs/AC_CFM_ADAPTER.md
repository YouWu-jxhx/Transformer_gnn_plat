# AC-CFM 数据接入

本适配器依据 ACCFMLab 的数据格式文档、交换文件生成器和真实导出实现。实测源提交为 `46285d36dbcc9cd823411110ce89d50c17bd5a6c`。支持交换 Schema 1–2 和观测修订 1–4。

~~~powershell
$work = '.workspace/accfm'
$version = .\scripts\power-ml.ps1 -m gridml ingest --workspace $work --adapter ac-cfm --frequency 60 $scenarioFolders
.\scripts\power-ml.ps1 -m gridml inspect --workspace $work $version --history 8 --horizon 12
.\scripts\power-ml.ps1 -m gridml run --workspace $work --dataset $version --config configs/cascade-accfm.yaml
~~~

- Schema 1 至少需要场景目录的 `metadata.json`、`events.jsonl` 和 `numeric.mat`。GridML 对原始字节定指纹，并标注旧版没有上游校验清单。
- Schema 2 核对 `checksums.json` 中的六个文件。上级目录有冻结计划时，核对 `plan.json`、`plan.mat`、清单及算例。缺计划时记录来源缺口，正式事件监督默认排除该 Episode。修订 3 及以上也核对前置矩阵与冻结 MAT 计划一致。原生 MATLAB 图、CSV 传播图和 OPF 子问题仍可通过原始文件定位。
- `pre_bus/gen/branch` 建立冻结工况与设备原始行号。母线使用 BUS_I，支路和机组使用原行号。原算例哈希限定映射范围，保留并联线路和同母线机组。保留阶段、代数、局部深度、图父节点、供电结果、潮流、事件及终态。
- `GridCase → OperatingCondition → InitialFault → Trajectory → Events` 分别表达。Episode 保留计划、场景号和种子。同一工况与初始扰动的重导出共享 `source_group`，并保有独立来源记录。
- `journal_step` 的 0 为前置工况，之后为上游观察日志序号。岛内快照按原行号映射，并保留观测范围。岛外设备不会仅因缺乏局部观测被判定为消失。模型历史电压使用已知前置工况和明确收敛的 PF 返回值。终态收敛性保留未知，终态另行存储。
- 线路目标使用显式初始或 OL 跳闸事件。修订 4 使用 `action_applied` 的写入坐标。对旧观测，若 OL 前一帧是为该动作创建的图节点，则把事件对齐到已经停运的那一帧。预测时排除截止点之前已停运支路，间接失供另有状态记录。故障预测的秒级窗口需要可比较的实际时间。

划分诊断可检查网架身份、网络规模、工况、初始故障、Episode、原始物理来源和实际窗口交集。`topology` 和 `installed_structure` 使用保留并联重数且对母线重编号不变的结构签名，签名相同的网络同组。`mapped_topology_count` 按稳定母线标签与在线支路诊断。日志位置适合单场景窗口，跨场景时间外推需要共同物理时间基准。

配置 `quality_policy: exclude` 记录本次实验排除的样本和原因，原始数据仍可审查。短轨迹筛选会改变评估分布，尤其是在结局关联轨迹长度时。

## 当前验证配置

`configs/power-flow-accfm.yaml` 要求原始设备范围和求解前母线模式可匹配。优先选择第一条满足输入条件的全网 PF 输入，只有同谱系、紧随其后且明确成功的生产结果成为标签。旧处理版本的规范 JSON 仍可读取。若要从已经处理的旧输出重建此配对，请从原交换文件重导入，以保存 VG、阶段和日志信息。

`configs/cascade-accfm-sliding.yaml` 按初始故障隔离 Episode，然后以历史 8、预测 12 和步长 8 展开。短尾巴只保留有观测的目标。待审、未知动作及不完整轨迹默认无法提供可靠负例。`gridml inspect --minimum-window-coverage <0-1>` 可重新生成覆盖报告。

修订 4 保留 `terminal_audit` 与 `summary.terminal_status`。终态电气审查和模型结案各有状态。角差无界与未声明的额定值按列读取，支路仍保留原行号。使用旧版处理数据的实验需从原始交换归档重新导入，以生成有效动作坐标和完整账本区间，新训练使用更新的目标合同。

## 事故后受控线路关键性

将 AC-CFM 修订 5 的两个场景目录传给标签工具。两个目录由同一个 `accfmlab.paired_intervention` 批次产生。需要开启状态留存。

```powershell
python scripts/label_accfm_pair.py <控制组目录> <处理组目录> --workspace <分析目录> --frequency 60
```

导入验证冻结计划、检查点及紧随其后的实际支路开断。生成标签要求两组的初扰、工况、求解前历史和电气状态匹配，检查点匹配同岛最近的成功潮流，且两组完成并通过终态电气审查。后果默认使用处理组与对照组的最终失供比例之差。选择 `--outcome cascade_size` 时，统计初扰后新增支路停运数，扣除受控开断本身。

准稳态试验的对照终点定义为两组分别完成全部保护和分岛求解，保留各自实际日志长度。秒级试验继续需要共同的固定秒数窗口。工具保存试验版本、标签版本及前缀摘要。故障预测、级联预测和自然线路易感性入口排除受控配对试验。

## 独立评估归档的类别支持

`scripts/audit_accfm_holdout.py` 根据冻结清单逐场景读取另一个带快照的归档。工具排除与开发数据重合的工况和完整初始事故集合，以研究配置的窗口、观测和标签规则统计正例、负例和未知项。输出保留场景路径、冻结计划散列和每场景计数，可在训练前检查独立评估集的类别支持。
