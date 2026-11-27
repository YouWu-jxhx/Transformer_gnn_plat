# 科研能力更新

本文是对应版本的历史记录。当前实现和实验见 [科研可靠性验收](RELIABILITY_VERIFICATION.md)。

变更以 `4eb25ff` 为基线。可复现的测试命令和边界见 [验证报告](RESEARCH_VERIFICATION.md)。

| 原有缺口 | 更新及涉及文件 | 验证状态 |
| --- | --- | --- |
| GraphSAGE 仅依赖节点与拓扑 | `models.py` 增加 GINE，边参数、掩码、在役信息和双向弧方向进入消息 | 已通过单元及训练测试 |
| 状态序列 GRU 未消费事件 | `event_inputs.py`、`representations.py`、`models.py` 增加事件设备索引和帧内融合 | 已通过时间泄漏、训练和推理测试 |
| 仅有静态 MATPOWER 接口 | `accfm.py`、`accfm_states.py`、`domain.py` 接入真实交换文件与冻结计划 | 已验证两种 Schema 及真实小规模训练 |
| 实验分组、质控证据不足 | `data.py`、`dataset_audit.py`、`splits.py` 保存数据质量、窗口覆盖与实际集合交集 | 已实现并测试 |
| 物理校验只在训练后 | `physics_loss.py`、`physics.py`、`tasks.py` 增加可微 AC 残差。通用训练器接受批次上下文 | 已验证解析算例与训练路径，规模化待验证 |
| Probe 集中于 Decoder | `interpretability.py`、`probe_pipeline.py` 支持张量布局、线性或非线性 Probe、设备对齐激活替换 | 已实现并测试 |
| 无异构图训练路径 | `models.py`、`representations.py` 接入 HeteroConv、动态设备特征与支路顺序恢复 | 已实现并测试 |

GraphSAGE、MLP、Graph Transformer、原时序 GRU、六个任务和既有 CLI 继续可用。格式 3 的旧最佳权重可推理。跨源码版本续训须显式传入 `--allow-source-change`。数据指纹、配置、划分、预处理仍须一致，旧源码指纹进入实验记录。

PyG 算子实现参考 [GINEConv](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.conv.GINEConv.html) 和 [HeteroConv](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.conv.HeteroConv.html)。
