# 训练与推理

Batch 包含 model_input、Target 字段和可供结果展开的逐样本实体元数据。TrainingEngine 通过 Task 调用 loss 和 metrics。使用调用者提供的模型、优化器及可选调度器。支持 CPU/CUDA、梯度裁剪、CUDA AMP、早停、完整 checkpoint 及批量推理。恢复边界为完整 epoch。内置 iterable 由 epoch/seed 生成顺序，使用其他采样器时由调用者负责其恢复合同。

使用 `TrainingEngine.fit(train, validation, ...)` 只接触训练和验证集；最终由 `evaluate(test)` 与 `predict(test)` 访问测试集。`last.pt` 存续训所需模型、优化器、调度器、Scaler、epoch、global step、RNG、最优权重、配置和实验标识。恢复时可重新生成用于推理的 `best.pt`。加载器使用 PyTorch 的安全权重反序列化方式。借助 `gridml predict` 可从 `best.pt` 对独立、未标注数据集批量推理，复用训练统计量及输入表示。

## 采样和恢复

`prepare` 返回的 Split 以父样本为单位，时序 Batch 会额外带 `episode_id`、`window_start`、`window_id` 和历史/未来坐标。部分目标使用 `Target.mask`，其中超出记录范围的未来坐标为 null。Checkpoint 同时记录特征布局、窗口配置和训练集合统计。

推理使用相同历史覆盖及布局设置，不要求存在未来标签。旧级联格式 3 的最佳权重仍可推理。由于新标签掩码改变，跨源码迁移旧级联续训会明确提示使用原修订。
