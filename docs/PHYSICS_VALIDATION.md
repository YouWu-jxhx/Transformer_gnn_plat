# AC 物理验证

潮流阶段首先读取原始观测中的并联 G/B，包括补救求解的临时切换。阶段配对要求输入和结果的电纳相同。

对连接两母线的支路计算复变比 τe^{jθ}、π 型两端导纳和两端电流。支路功率为 baseMVA × V × conj(I)。母线注入包括支路流入功率与并联导纳，按 MW/Mvar 输出。每个在运分岛须明确参考母线。额定 MVA 取两端视在功率的最大值计算负载率。零额定值由 Adapter 转为未声明的额定值。

验证报告保存检查名称、阈值、误差、覆盖数、通过状态及原因，分别检查电压、参考角、P/Q 残差、两端功率、线路容量和带设备 ID 的发电机约束。独立的 Solver 调用接受 Case/Condition，返回参考 Snapshot，并可与同一物理约定下的模型值比较。潮流报告按通过、失败、不适用和未评估计数。`equation_consistency` 与 `operating_limits` 分别汇总，旧的综合字段仍可读取。缺少机组、线流、参考角或其他必要量时，不能算作可行样本。独立 Solver 报告按 VM、VA、MW、Mvar 分别比较并保留逐设备误差。当前模型只覆盖平衡三相正序稳态，使用指定母线模式，AC OPF 和自动限值切换的求解属于外部数据来源。

参考 [MATPOWER 支路导纳实现](https://github.com/MATPOWER/matpower/blob/master/lib/makeYbus.m)。

## 可微 AC 训练与报告

`physics.weights` 可选 `active_balance`、`reactive_balance`、`terminal_flow`、`voltage_bounds`、`generator_p_bounds`、`generator_q_bounds`、`thermal_bounds`、`loading`、`voltage_setpoint` 及 `reference_angle`。P、Q 和端口流使用同一案例 MVA 基准，电压按标幺值，角用弧度，热约束用最大两端视在功率与额定容量的比值。每项按其有效元素数聚合，停运支路和缺失比较量会屏蔽。计算以原始阻抗和设定值为准，独立于输入标准化。所有新 PF 训练均在训练集按目标通道拟合尺度，电压相角的监督误差按周期折返。流量仍以案例 MVA 基准的标幺值传给物理损失。P 平衡使用有计划值的 PQ/PV 母线，Q 平衡使用有计划值的 PQ 母线。配对的输入与输出须有相同的在役母线模式。Slack 出力和 PV 无功不进入新阶段输入，多个在线机组保持独立。物理方程配置默认只加权方程项；显式加权运行限值时，只在参考确认该约束满足的样本上加罚，真实越限和无参考样本继续保留。

传统布局在满足相应输入覆盖时检查合计发电量上下界。异构 PF 研究布局支持逐机组 PG/QG、机组限值残差，以及已知负荷时的输出功率平衡。对参考输入施加的约束和模型一致性分别报告。自动 PV/PQ 模式切换和 OPF 由外部数据源提供。离线核验脚本 `scripts/check_matpower_reference.py` 使用外部 MATPOWER `runpf`。

## 独立多母线基准

`operating.resolve_operating` 共享设备状态、计划注入和负荷聚合。显式 P/Q 在物理上可指定的母线优先使用。由设备推导时，在线设备任一必要分量未知即遮蔽该分量。物理损失使用当前外生输入，不把参考解注入损失输入。

测试使用独立 MATPOWER 8.1 产生的六母线参考，覆盖 Slack、PV、PQ、独立分岛和孤立母线，以及并联支路、变比、移相、并联导纳、停运支路和停运机组。对应测试检查物理残差、界限违反和 Mask 后的有限反传。生成命令见 [验收报告](RELIABILITY_VERIFICATION.md)。 [MATPOWER 参考手册](https://matpower.org/docs/MATPOWER-manual-8.1.pdf)

外部 MATPOWER 配对与 AC-CFM 阶段配对共用固定运行条件校核。同一 Slack 母线仅首台在役发电机的 PG 用于平衡。报告分别核对电压和输出 P/Q 的方程自洽性，以及指定 PQ/PV 注入和逐机固定出力。支路角差限值有数据时加入运行约束报告。
