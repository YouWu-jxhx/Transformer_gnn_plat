# 技术决策

| 决策 | 选择理由 | 替代方案 | 代价 | 可调整性 |
| --- | --- | --- | --- | --- |
| 指定 Conda power-ml、CPython 3.11、uv 锁及 Windows x64 cu126 轮子 | 沿用已可用的 CUDA PyTorch，补充依赖放入项目目录并校验哈希 | 独立 venv、单独 CPU 锁 | 其他平台或不同驱动组合需重新验证 | 更换索引、目标平台后可重新锁定 |
| 明确物理单位的不可变 Pydantic 对象 | 输入验证、导出及数据哈希共享同一序列化规则 | 无校验 dataclass、表格贯穿全栈 | 大规模数据逐样本解析有开销 | 可增加列式存储 Adapter |
| 支路实体和消息弧分别索引 | 平行线、停运线路和两端量需要保持原始语义 | 直接把 PyG 边当设备 | 要维护两套索引 | 保留稳定 ID 即可更换表示 |
| Task 决定损失与评价，Trainer 消费批次合同 | 允许模型、数据表示和科学目标独立扩展 | 单一固定 Lightning 模块 | 需维持通用合同和测试 | 可直接调用 PyTorch 自定义训练 |
| 内容寻址数据及本地文件实验记录 | 快照可独立追溯，离线可用 | MLflow、数据库 | 查询能力有限 | 可复用 JSON 记录接外部跟踪后端 |
| 使用解析两母线潮流与多尺寸合成图验收 | 物理正误可验证，实验无需仿真器和外部数据 | 只用真实公开算例、运行第三方求解器 | 不覆盖真实分布与工程规模 | 通过 Adapter 增加公开或自有数据 |
| Git 初始化与工作区分离 | 可逐步提交，避免模型产物进入源码管理 | 目录内存储所有产物 | 需指定实验路径 | CLI 和配置可切换路径 |

参考 [PyG 安装说明](https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html)、[PyTorch 轮子索引说明](https://pytorch.org/get-started/previous-versions/)、[MATPOWER Case Format](https://matpower.org/docs/ref/matpower7.0/lib/caseformat.html)。
