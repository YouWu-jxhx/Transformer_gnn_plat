# 模型 API

入口遵循 `model(model_input) -> dict[str, Tensor]`，由任务约定字段名。MLP 对每行编码，GraphSAGE 聚合一阶邻域，图 Transformer 将局部消息与逐样本的全局注意力结合。四种模型共用 Node/Edge/Graph 解码器。节点输出形状为 `[ΣN,K]`，支路为 `[ΣE,K]`，图为 `[B,K]`。

TemporalGraph 模型先逐帧编码空间图，再以稳定线路 ID 将两端状态与支路特征喂给 GRU，最后直接预测 `[ΣE,H]` 个离散阶段。历史长度固定于每个批次，动态 presence 隔离不存在的行。支持 PyTorch 模块自由组合，或以薄包装接已有模型。运行驱动只使用 `MODELS` 中的基线，自定义实验可传入普通模块。
