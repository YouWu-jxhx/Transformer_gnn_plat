# GridML 0.1.0 验收报告

本文是对应版本的历史记录。当前实现和实验见 [科研可靠性验收](RELIABILITY_VERIFICATION.md)。

验收日期为 2026-11-27，使用用户指定的 Conda `power-ml`。解释器为 CPython 3.11.18，PyTorch 为 2.14.1+cu126，PyG 为 2.8.1，CUDA 为 12.6，GPU 为 RTX 4060 Laptop。项目本地补充依赖通过 `uv.lock` 校验。初次检查时仓库为空，已初始化 Git。实验包含源码和数据的 SHA-256，Git Commit 在创建首个提交前为空。

## 已实现并实际验证

- 规范数据结构、设备和源数据映射、内容寻址数据版本、质量报告、分组及按时间划分、仅在训练集拟合的预处理。
- 静态 PyG、异构图、部分观测和历史动态图表示。不同图尺寸、并联线路、停运、缺失和观测时间均有回归覆盖。
- MLP、GraphSAGE、图 Transformer、GraphSAGE–GRU，节点、支路和图级解码，以及自定义 Task、模型、Adapter 和输入表示。
- CPU 和 CUDA 各跑通六个任务。CPU 恢复训练与连续训练得到完全相同的训练记录和权重。恢复时可重建缺失的最佳权重文件。CUDA 混合精度潮流训练从第 2 个 epoch 的 Checkpoint 继续至第 4 个 epoch。
- AC 方程和约束检查，批量推理，命名层激活 NPZ 往返，两层的线性和非线性 Probe，以及作用域干预与 CKA。
- 27 项 pytest 通过，Ruff 检查和格式检查通过，依赖锁校验通过。构建的 wheel 已安装至验证目录并用 `power-ml` 运行 CLI。PyTorch 组合有一条上游 TorchScript 弃用提示。

## 代表性结果

CPU 各任务训练 16 个 epoch。潮流数据有 64 个解析工况。其他任务使用 64 个合成样本，包括 4 到 7 母线的图。CUDA 六条任务流程各跑 4 个 epoch，使用 32 个样本。合成任务用于核查程序行为和指标计算。

| CPU 任务 | 测试结果 | 数据边界 |
| --- | --- | --- |
| AC 潮流代理 | 电压幅值 MAE 0.00725 p.u.，角度 MAE 0.00615 rad | 13 个解析工况。幅值 R² 为 −0.282 |
| 线路故障预测 | AP 0.931，ROC-AUC 0.906 | 112 个线路标签，隔离网络算例 |
| 线路故障识别 | AP 0.926，ROC-AUC 0.893 | 112 个线路标签，带显式观测截止点 |
| 线路易感性 | 概率 MAE 0.0856，Spearman 0.842 | 16 个线路标签，隔离工况组 |
| 级联关键性 | 合成后果 MAE 0.251，Spearman 0.877 | 112 个线路标签，隔离网络算例 |
| 动态级联 | AP 0.420，第 1 步 0.515，第 2 步 0.288 | 112 个线路–时间标签，按完整轨迹隔离 |

解析潮流是无损两母线网络，发送端电压为 1 p.u.，支路电抗为 0.2 p.u.。利用解析式生成接收端 P/Q，独立使用复导纳校验。13 个测试工况的 130 项参考检查全部通过，最大数值误差约为 1.07×10⁻¹³。模型预测处于测试电压范围，仍超过方程和设定点容差。最大有功注入残差约为 18.13 MW，无功约为 9.61 Mvar，端口潮流约为 16.42 MW/Mvar。结果表明当前潮流基线尚不能用于需要严格物理可行性的计算。

故障预测 Transformer 录制 12 份激活，覆盖支路解码器的两层。记录了四个 Probe，测试激活的线性 CKA 为 0.9785。分数用于评估表征可解码性及相似度。分类和易感性标签来自合成规则，未估计实际电网的故障概率或因果机制。

单线程 CPU 性能检查覆盖 8、32、128、512 节点。512 节点中位前向耗时约为 MLP 0.57 ms、GraphSAGE 0.76 ms、图 Transformer 10.76 ms。这组数字取自单次本机运行，覆盖前向传播。

公开格式验证实际导入 PGLib-OPF v23.07 五母线算例，检查 5 个母线、6 条支路和源哈希。该文件仅提供算例输入，未用于训练或物理基准。源文件 SHA-256 为 `cadf7501a15c2d508820493cef6acc85757274197e74c40bcec4fc4ecf619e6f`。数据为 CC BY 4.0。 [PGLib-OPF v23.07 算例](https://github.com/power-grid-lib/pglib-opf/blob/v23.07/pglib_opf_case5_pjm.m)

## 可追溯的本地证据

| 证据 | 相对项目根目录 |
| --- | --- |
| 解释器、依赖和 CUDA | `.workspace/verification/logs/environment-final.txt` |
| 27 项测试明细与恢复用例 | `.workspace/verification/logs/tests-final.txt` |
| 源码检查、依赖锁及 wheel 安装 | `.workspace/verification/logs/lint-final.txt`、`lock-final.txt`、`wheel-install-final.txt` |
| CPU 和 CUDA 端到端记录 | `.workspace/verification/cpu-final/demo-summary.json`、`.workspace/verification/cuda-final/demo-summary.json` |
| 混合精度断点恢复 | `.workspace/verification/logs/amp-final.txt`、`.workspace/verification/cuda-final/experiments/amp-recovery/experiment.json` |
| 每个实验的训练、权重及预测 | 对应实验目录的 `experiment.json`、`training.json`、`predictions.json`、`last.pt`、`best.pt` |
| 物理和可解释性产物 | 潮流实验的 `physics.json` 和故障预测实验的 `probes.json`、`activations.npz` |
| 多模型、三种子比较 | `.workspace/verification/cpu-final/comparisons/1b26398b7c89/comparison.json` |
| 未标注 PGLib 算例批量推理 | `.workspace/verification/public-inference.json`，导出 40 条按设备 ID 对齐的结构记录 |
| 基线性能 | `.workspace/verification/benchmark.json` |
| Wheel | `dist/gridml-0.1.0-py3-none-any.whl` |


## 已知边界与下一步

当前版本可作为受控科研实验的工程底座。真实数据上的泛化、专业外部求解器对照、其他操作系统及工业规模尚未完成验证。MATPOWER 输入可保留 PV/PQ、限值和基准语义，GridML 自身的物理检查采用已给定的模式。平衡三相 AC PF 之外的模型、AC OPF、自动 PV/PQ 切换求解、未预知设备出现、复杂多事件级联与模型专有激活干预仍需专门实现或验证。基础异构表示可批处理，自带图模型通过静态或时序基线验收。

新项目尚无提交和许可证选择，源码及验证文件保存在本地。分项审查见 [独立审查视角复核](INDEPENDENT_REVIEW.md)。
