# Midlayer 采样脚本

这些是研究期间的离线采样工具。只需要重建已发布的 GLM-5.3 表时，运行上级目录的 [rebuild.py](../rebuild.py)。它直接读取已归档的数值，省去重新生成 KernelPlan 和预测每个 kernel 的步骤。

如需检查前向计划的来源，先看 [gxscan.py](gxscan.py) 的 setup 和 job。setup 沿用 gm2.py、alt_branch.py、probe_models.py、native_check.py 中的执行计划构造逻辑。job 调用外部 ArchPrism 的 predict_kernel_plan，按 rank 统计非通信、非显式拷贝时间。gmdiag2.py 汇总单个模块，gxpack.py 生成分阶段时间及 Indexer 时间。

原工作区的采样布局使用独立目录。在该目录放置这里的七个 Python 脚本，并在其下两级路径放置兼容的 ArchPrism dev 源码和依赖。此前使用的 dev 参照提交为 `7c205833af3eed8b305497366aca67fb5453422d`。上游依赖、原请求文件和所有历史实验窗口不随本目录分发。不要在存放其他历史实验的目录里生成同名输出。

```text
workspace/
  gxscan.py  gm2.py  alt_branch.py  probe_models.py
  native_check.py  gmdiag2.py  gxpack.py
  upstream/dev/    # src/, configs/ and native dependencies
```

在 upstream/dev 下设置 PYTHONPATH 包含该源码根目录。命令 `python ../../gxscan.py matrix 1 1` 选择第一片，最后一个数字控制进程数。分片编号为 1 到 4。内置 early、matrix、edge 三组扫描，额外窗口使用工作区中单独准备的 JSON 文件。运行前先审阅任务规模。矩阵可能需要大量主机时间。独立工作区内的 gx23 目录接收结果。在 workspace 下运行 `python gxpack.py packed.gz` 汇总该次扫描。

这些原始脚本保留开发时的相对目录和特定模型假设，未在公开包中重新执行全套扫描。重新采样一个子集不会生成完整发布表。历史压力点包含更长上下文，在线版本仍拒绝总长度大于 262,144 的请求。更换 GPU、并行配置、模型或后端版本时要重新生成并验证参考数据。
