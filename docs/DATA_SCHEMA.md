# 领域数据与表示

GridCase 包含基准 MVA、频率 Hz、Bus 基准 kV、Branch、Generator、Load 和 Shunt。Branch 保留稳定 ID、from/to 方向、阻抗和充电电纳标幺值、额定 MVA、停运状态、变比和以弧度记录的移相。Transformer 通过 Branch.kind 表达。Origin 用 Adapter 数据源和原始 ID 标记记录。设备 ID 在 Case 内全局唯一。MATPOWER 无设备主键的表使用源文件行号加设备类型作为 ID。跨版本行重排或合并前需提供固定设备映射。Pydantic 冻结外层记录，字典字段由调用者按值使用。

OperatingCondition 只存外生输入。GridSnapshot 单独保存解、净注入（发电减负荷，以 MW/Mvar 计）、两端均以流入支路为正的功率、有效状态与标签来源。GridCase 的支路库存可含停运或不在场设备。设备缺席由 present=False 显式标明。缺失标量用 null，零是合法值。Measurement 带来源、质量、时间、单位与显式观测状态。Trajectory 由严格递增的 Snapshot 与有序 EventRecord 组成。设备增删由同一 Case 库存与逐帧 presence 记录表示。时序预测的库存必须在输入截止时已知。真正未知的新增资产需另行定义候选集和输出合同。

静态 PyG 行 `[N,F]` 节点、`[E,G]` 支路和 `[2,A]` 消息弧分开存储。每个在场、投运支路生成两条有向消息弧。支路实体保留停运和缺席行，可输出一行预测；监督掩码表达可预测性。HeteroData 用独立支路、设备类型和母线关系。时序使用 `[E,T,H]` 设备优先张量，设备 ID 在历史帧对齐，另有 presence 和时间字段。

## AC-CFM 渐进扩展

原有字段和数据集 Schema 1 继续读取。新增可选 `InitialFault`、`SimulationProvenance`、快照的本地观测范围、负荷与阶段字段、轨迹终态及 `time_axis`。旧记录默认使用秒，无独立终态和仿真元数据。AC-CFM 导入记录明确使用 `journal_step`。存量文件无须重写。详细字段语义见 [AC-CFM 接入](AC_CFM_ADAPTER.md)。

异构图提供 Bus、Branch、Transformer、Generator、Load、Shunt 各类节点。机组限值与调度、负荷以及在役状态来自截止前信息。设备可选附加测量及缺失掩码，按变量、单位、时刻和来源选择。在线关系排除停运支路和设备。支路实体仍保有原始顺序索引。

## 配对、时标和覆盖率

`GridSnapshot.voltage_setpoints` 保存从已知设备输入取得的 VG，单位为 p.u.。没有该值时保留缺失。`Sample.power_flow_input` 标识派生任务视图的求解前坐标。`label_protocols` 用于预计算监督，包含来源、协议、分母、分布、条件后果和可选窗口。

兼容字段 `EventRecord.time_s` 和 `GridSnapshot.time_s` 在轨迹内记录由 `Trajectory.time_axis` 确定的坐标。使用 `journal_step` 时必须是非负整数，导出到 `journal_step` 而非秒字段。设备覆盖率按在役库存为分母。额定负载率还要求设备有额定容量。未观测、停运和缺席分别计数。
