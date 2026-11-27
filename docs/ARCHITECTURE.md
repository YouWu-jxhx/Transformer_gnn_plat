# GridML 架构

数据源经 Adapter 转为 Case、Sample 或 Trajectory。数据层在工作区保存内容哈希、来源和质量报告。划分以 Sample 元数据或完整 Episode 为单位。Representation 读取静态参数、截止时刻可用的工况和观测，生成 PyG 或自定义模型输入。任务独立生成有掩码的监督字段。训练器负责优化及恢复。预测完成后按样本和设备 ID 展开至可追踪记录。物理验证、模型解释及实验汇总均可独立调用。

| 模块 | 输入与输出 | 上游依赖 |
| --- | --- | --- |
| domain | 有单位、ID 与状态的对象 | Pydantic |
| adapters、data | 外部字节或表格 → GridCase/数据版本 | domain |
| splits | 样本元数据 → 训练/验证/测试成员 | 标准库 |
| representations | 工况、拓扑或测量 → PyG Data/HeteroData、时序张量 | domain、PyG |
| models | 批量输入 → 命名预测字段 | PyTorch、PyG、contracts |
| tasks | 原始目标 → 监督字段、损失和指标 | domain、contracts、metrics |
| training | batch、模型和 Task → 优化、推理和 Checkpoint | contracts、PyTorch |
| physics | 电压、注入和限值 → 有阈值的独立检查 | domain、NumPy |
| interpretability | 命名层输出 → 带上下文的激活和 Probe | PyTorch |
| experiments、cli | 可验证的配置 → 数据与实验记录 | 按入口组合以上模块 |

扩展时提供结构兼容的 Adapter、Task、普通 nn.Module 或批次转换器。跨模块使用的张量、实体顺序和时间轴约定见相应 API 文档。新模块仅在有实际实现时创建。

## 科研扩展

AC-CFM 原始目录由独立 Adapter 转换为规范对象。时序打包将历史日志索引到物理设备和批次偏移。同步出现的事件按设备与帧聚合。异构图路径复用构造器、划分、训练引擎和推理入口，带线路及变压器的批次按物理支路顺序恢复后再解码。

物理约束在 Task 中通过通用上下文和可加总残差接受未归一化的电网输入。模型不读取原始场景。训练器只组合通用目标项，评估时按项累加有效元素数。Probe 和源比对作为训练后的独立分析入口。

## 时间窗口与潮流输入

入口首先校验领域记录和任务准入条件。训练器收到的潮流输入由 `task_inputs` 按 pre-solve 状态构造，配对结果仅作目标或验证。静态特征、AC 损失和物理验证均通过 `operating` 解析计划注入。DatasetStore 保留原始数据与审计指纹。

轨迹以 Episode、物理来源和实验分组划分。历史窗口在各集合内部展开。只用训练集合的有效历史帧拟合标准化，每个原始帧拟合一次。模型输入带设备顺序和历史坐标。标签和导出另有未来坐标及掩码。
