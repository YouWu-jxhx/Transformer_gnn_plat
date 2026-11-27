# 训练与推理

Batch 包含 model_input、Target 字段和可供结果展开的逐样本实体元数据。TrainingEngine 通过 Task 调用 loss 和 metrics。使用调用者提供的模型、优化器及可选调度器。支持 CPU/CUDA、梯度裁剪、CUDA AMP、早停、完整 checkpoint 及批量推理。恢复边界为完整 epoch。内置 iterable 由 epoch/seed 生成顺序，使用其他采样器时由调用者负责其恢复合同。

使用 `TrainingEngine.fit(train, validation, ...)` 只接触训练和验证集；最终由 `evaluate(test)` 与 `predict(test)` 访问测试集。`last.pt` 存续训所需模型、优化器、调度器、Scaler、epoch、global step、RNG、最优权重、配置和实验标识。恢复时可重新生成用于推理的 `best.pt`。加载器使用 PyTorch 的安全权重反序列化方式。借助 `gridml predict` 可从 `best.pt` 对独立、未标注数据集批量推理，复用训练统计量及输入表示。
