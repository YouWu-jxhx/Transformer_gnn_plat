# AC-CFM 数据接入

本适配器依据 ACCFMLab 的数据格式文档、交换文件生成器和真实导出实现。实测源提交为 `46285d36dbcc9cd823411110ce89d50c17bd5a6c`。支持交换 Schema 1–2 和观测修订 1–3。

~~~powershell
$work = '.workspace/accfm'
$version = .\scripts\power-ml.ps1 -m gridml ingest --workspace $work --adapter ac-cfm --frequency 60 $scenarioFolders
.\scripts\power-ml.ps1 -m gridml inspect --workspace $work $version --history 8 --horizon 12
.\scripts\power-ml.ps1 -m gridml run --workspace $work --dataset $version --config configs/cascade-accfm.yaml
~~~

- Schema 1 至少需要场景目录的 `metadata.json`、`events.jsonl` 和 `numeric.mat`。GridML 对原始字节定指纹，并标注旧版没有上游校验清单。
- Schema 2 核对 `checksums.json` 中的六个文件。上级目录有冻结计划时，核对 `plan.json`、`plan.mat`、清单及算例。缺计划时记录来源缺口。原生 MATLAB 图、CSV 传播图和 OPF 子问题仍可通过原始文件定位。
- `pre_bus/gen/branch` 建立冻结工况与设备原始行号。母线使用 BUS_I，支路和机组使用原行号。原算例哈希限定映射范围，保留并联线路和同母线机组。保留阶段、代数、局部深度、图父节点、供电结果、潮流、事件及终态。
- `GridCase → OperatingCondition → InitialFault → Trajectory → Events` 分别表达。Episode 保留计划、场景号和种子。同一工况与初始扰动的重导出共享 `source_group`，并保有独立来源记录。
- `journal_step` 的 0 为前置工况，之后为上游观察日志序号。岛内快照按原行号映射，并保留观测范围。岛外设备不会仅因缺乏局部观测被判定为消失。模型历史电压使用已知前置工况和明确收敛的 PF 返回值。终态收敛性保留未知，终态另行存储。
- 线路目标使用显式初始或 OL 跳闸事件。预测时排除截止点之前已停运支路，间接失供另有状态记录。故障预测的秒级窗口需要可比较的实际时间。

划分诊断可检查网架身份、网络规模、工况、初始故障、Episode、原始物理来源和实际窗口交集。网架指纹保留并联重数，按稳定母线标签与在线端点判定。没有进行图同构规范化。日志位置适合单场景窗口，跨场景时间外推需要共同物理时间基准。

配置 `quality_policy: exclude` 记录本次实验排除的样本和原因，原始数据仍可审查。短轨迹筛选会改变评估分布，尤其是在结局关联轨迹长度时。
