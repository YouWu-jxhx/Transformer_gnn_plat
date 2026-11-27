# 模型 API

入口遵循 `model(model_input) -> dict[str, Tensor]`，由任务约定字段名。MLP 对每行编码，GraphSAGE 聚合一阶邻域，图 Transformer 将局部消息与逐样本的全局注意力结合。四种模型共用 Node/Edge/Graph 解码器。节点输出形状为 `[ΣN,K]`，支路为 `[ΣE,K]`，图为 `[B,K]`。

TemporalGraph 模型先逐帧编码空间图，再以稳定线路 ID 将两端状态与支路特征喂给 GRU，最后直接预测 `[ΣE,H]` 个离散阶段。历史长度固定于每个批次，动态 presence 隔离不存在的行。支持 PyTorch 模块自由组合，或以薄包装接已有模型。运行驱动只使用 `MODELS` 中的基线，自定义实验可传入普通模块。

## 新增模型名

- `edge_gnn` 使用 GINE，按 `arc_branch_index` 取得每条消息弧的支路特征，并追加原始 from/to 方向符号。节点头依赖这些消息。
- `event_temporal` 沿用帧内空间模型和 GRU。EventEncoder 输入是事件类型、设备类型和截止点相对位置。分别将 from 端、to 端和直接线路的同帧事件求和融合。首版保留同帧聚合。未知事件类型通过独立的词表项表示。
- `hetero` 以设备独立编码器和两次分关系消息传播获得表示。按线路及变压器的批次偏移恢复物理支路原始顺序，再用节点、边或图级头预测。GraphSAGE 基线与原有静态、时序模型保留。
