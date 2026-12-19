# 128 Cell 选址开销与 Fast、Detail 估时路径

## 1. 优化前主进程的选址开销

[原运行](ring128_shared_light/fresh/profile.json)中，17.9398 秒是 2,048 次请求选址的累计墙钟时间。平均每请求 8.76 ms，每个候选摊到约 68.4 微秒。本次从零生成相同的两小时动态负载，额外加了分段计时。[复测数据](ring128_selection/fresh/profile.json)中选址函数内部累计 16.5637 秒。两次各运行一次，分项使用复测自己的分母。探针开销与机器负载会影响测量。单 Cell 对照的启动与这次复测尾部有短暂重叠。

当前策略是 [least_loaded_per_turn](../astermind/engine/policies/scheduling.py#L23)，该场景没有配置离线路由帧。每个请求循环 128 次，先检查长度和路径可达性，再对候选的三项按字典序取最小值。

1. [未完成请求数](../astermind/engine/simulation.py#L323)由主进程增减维护，已分配且处于输入或计算状态、还未完成计算的请求计入。这里不按 token 加权。
2. 若负载相同，比较网关与入口设备所在卫星的三维直线距离。无位置数据时使用路由距离。本次 524,288 次位置读取都有结果。
3. 负载与距离都相同，再按 Cell ID 选定。此后才为实际选中的目标传输请求。该策略没有为每个候选调用 vLLM、预测一个 Batch 或试传一次请求。

| 复测中互斥分段 | 秒 | 占选址 |
|---|---:|---:|
| 网络帧有效性检查 | 0.215 | 1.30% |
| 选路与路径表查询，含未命中搜索 | 1.379 | 8.32% |
| 将网络节点映射到设备路径 | 1.706 | 10.30% |
| 汇总路径带宽、延迟和同星判断等 | 5.408 | 32.65% |
| 其他路由处理，含逐跳资源键构造、边有效性检查、结果封装及计时开销 | 4.735 | 28.59% |
| 端点坐标与几何距离 | 2.416 | 14.59% |
| 其余逻辑，含过滤、查负载、构造候选与取最小值 | 0.705 | 4.25% |

前五行合计 13.443 秒，占 81.16%。[路径表](../astermind/engine/policies/routing.py#L147)命中 261,120 次，只有 1,024 次真实搜索，共 0.227 秒，已计入选路。8 波请求分别在 8 个时刻到达，每个时刻 256 个请求共享同一个网关，每波选择期间只有 128 次新搜索。路径命中后，[TargetRoutes.route](../astermind/engine/comm/target_network.py#L230) 仍会生成设备路径和资源列表，随后 [FrameRoutes._result](../astermind/engine/comm/frame_surrogate.py#L46) 求瓶颈带宽和传播延迟。累计返回 23,856,384 个设备链路资源条目，每次平均 91.00 个，包含星内设备连接，不能解读为星间跳数。网络帧重建次数在选址调用区间内为 0。

**已实现快照查表**　见[优化后对照](Fast选址快照对照.md)。对有请求的时间窗口，按网关预先计算可达性和几何距离，保留逐请求的长度过滤、负载比较和原路径表的访问顺序。

## 2. 一次 Fast 请求级 Batch

```text
主进程给出请求和允许推进的仿真时间
  ↓
Cell 的原生 vLLM Scheduler 决定本批请求、token 和 KV 分配
  ↓
scheduled_rows 读出每条请求的 phase、query、history、replica、logits
  ├─ Predictor.estimate → 代表层的算子组估时 → 按层数汇总 → 输出头
  └─ RankProgram → 各类通信的参与卡、数据量和重复次数 → 通信估时
  ↓
FastModeExecutor 推进本地仿真时间，完成后向 Scheduler 反馈
  ↓
继续下一批，或将请求级进度、完成和外部通信需求交给 Engine
```

[RequestWorker](../astermind/engine/compute/request_worker.py#L79) 在原生工作进程中执行本地调度循环。[CellCompute.predict](../astermind/engine/compute/cell_compute.py#L113) 读出真实调度结果。query 是本批新增计算的 token 数，history 是该请求之前已经计算的 token 数。这使分块 Prefill、Decode 和前缀复用后的长度进入公式。logits 表示这一步需要输出头的行数，Decode 或完成提示词的 Prefill 会计入。KV 的分配、容量和命中由调度器处理，预测器根据实际历史长度估算访问量，不逐块重现每次 KV 读写。

### Qwen3-8B，H200，TP2，PP1，DP1 的计算公式

[硬件模型](../astermind/engine/compute/fast_mode/hardware.py)将每一算子组的时间估为计算耗时和 HBM 访问耗时中较大者。实测捕获的 BF16 有效吞吐为 989.5 × 0.70 = 692.65 TFLOP/s，有效带宽为 4.8 × 0.96 = 4.608 TB/s。这两个效率是模型参数。各组分别取最大值后再汇总。

[分组公式](../astermind/engine/compute/fast_mode/mla_gqa.py#L104)中，H = 4,096，每卡 Q 宽度 Q = 16 × 128 = 2,048，KV 宽度 K = 4 × 128 = 512。令 n 为本批所有 query 的和，q、h 为单条请求的 query 和 history。BF16 每元素 2 字节。

| 算子组 | 工作量与数据量 |
|---|---|
| QKV 与输出投影 | 每卡权重数 W = H(2Q + 2K)，FLOPs = 2nW，字节数 = 2W + 2n(2H + Q + 2K) |
| 归一化等辅助项 | 单独按 4n(2H + 2Q + 2K) 字节估时，加入投影项 |
| GQA Attention | 可见 token 对数 V = Σ[qh + q(q+1)/2]，FLOPs = 4QV，字节数 = 4{K[Σ(q+h) + n] + Qn} |
| Dense FFN | 每卡权重数 W = 3H × 12,288 / 2，FLOPs = 2nW，字节数 = 2W + 8nH |
| 输出头 | 每卡词表权重数 W = H × 151,936 / 2，以 logits 行数替代 n 估计线性层，最后加一次 |

[Predictor](../astermind/engine/compute/fast_mode/predictor.py#L367) 初始化时统计每个 PP 阶段各类层的数量。这个模型的 36 层全部属于同一种 GQA + Dense 结构，因此每批只需对这一种结构估算一次，再乘 36，最后加输出头。其他模型按不同层类型分别计算。MoE 还可能使用期望激活专家数等近似，不能直接套用此表。

[RankProgram](../astermind/engine/compute/fast_mode/communication.py#L79) 预先组织 TP、PP 等通信。本例包含输入广播、Embedding AllReduce、每层 Attention 和 FFN 的 AllReduce，以及 logits AllGather。重复通信按操作、参与卡、数据量等合并计价再计入次数。整批计算估算缓存已关闭。Fast 内部仍有同构 FFN 子项复用和满足条件时的通信形状复用，Attention 会读取各请求真实历史。

本组各 Cell 只有一颗星，全部 97,851 批使用 Cell 本地通信估时。[执行器](../astermind/engine/compute/fast_mode/executor.py#L155)在该路径中将计算和通信时间相加。跨星 PP 需要共享链路状态时，[实时分段路径](../astermind/engine/compute/cell_network.py)保留跨星通信发生的位置，私有计算和星内通信可以合并，外部通信由共享网络处理。不能把本例的简单相加推广到所有拓扑。

### 真实批次示例

[Cell 000 的采样](ring128_selection/fresh/worker-40.json)中，第 2 批 main:1 有两个请求。r000-000 在 138 个历史 token 上 Decode 1 个 token，r000-128 同时 Prefill 634 个 token。因此 n = 635，V = 139 + 634 × 635 / 2 = 201,434，需要 2 行 logits。下表均为仿真时延，单位 ms。投影、Attention 与 FFN 已乘 36。

| 批次 | 投影及辅助 | Attention | FFN | 输出头 | 计算合计 | 通信 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill 138 | 0.409 | 0.013 | 1.215 | 0.135 | 1.773 | 1.083 | 2.856 |
| Decode 1 + Prefill 634 | 1.648 | 0.086 | 4.983 | 0.135 | 6.853 | 1.496 | 8.348 |
| 两条 Decode，各 1 个 | 0.329 | 0.013 | 1.180 | 0.135 | 1.657 | 0.425 | 2.082 |

各列独立四舍五入。独立复算 128 个进程中 514 个代表性样本的分组公式与计算合计，逐个与程序输出一致。通信列读取程序的实际报价。

## 3. Fast 为什么比 Detail 快

[DetailCompute.predict](../astermind/engine/compute/cell_compute.py#L85) 从同一种调度结果出发，通过 [prepare_step](../astermind/engine/compute/upstream/src/serving/execution.py#L687) 生成工作负载和每个 rank 的 KernelPlan，绑定所需内存信息。[predict_kernel_plan](../astermind/engine/compute/upstream/src/serving/kernel_lowering/kernel_predict.py#L384) 对非通信调用分组并复用等价预测，根据配置调用 Midlayer 或逐 Kernel Roofline。产生 TimedCall 和依赖关系后，[RuntimeBatchExecutor](../astermind/engine/compute/batch_executor.py#L133) 结合资源占用、依赖和通信推进时间。Detail 同样有复用，Kernel 记录数量不代表执行了同等数量的独立预测器调用。

Fast 避免构造完整的逐卡 Kernel 图、逐调用内存绑定与依赖事件，直接给出算子组的时间和阶段汇总。它保留实际组批、历史长度和通信需求，无法还原每个 Kernel 的启动、资源竞争、重叠和细粒度内存行为。切换为 Detail + Roofline 仍保留详细执行图，所以两者耗时不会因为使用了相同类型的公式就接近。

### 对齐的单 Cell 小实验

[原始结果](mode_qwen8/probe.json)。Qwen3-8B，TP2，同星两张 H200。128 输入、4 输出，4 批的调度数均为 128、1、1、1，历史长度分别是 0、128、129、130。三组统一批级时间线、共享链路、关闭前缀缓存、按批回传。各运行一次，Fast 一组与 128 Cell 复测收尾有短暂重叠。各项均为毫秒。

| 阶段 | Fast | Detail + Roofline | Detail + Midlayer |
|---|---:|---:|---:|
| 生成详细 Kernel 计划 | 无 | 686.94 | 667.26 |
| 计算预测函数 | 0.36 | 1,578.48 | 1,684.71 |
| 准备通信计划 | 43.69 | 487.99 | 521.20 |
| 组织调用和返回数据等 | 0.09 | 36.97 | 36.76 |
| **Cell 的 predict 总墙钟时间** | **44.14** | **2,790.39** | **2,909.93** |
| **整个事件循环墙钟时间** | **294.95** | **3,003.31** | **3,125.44** |
| **模拟出的请求端到端时延** | **12.521** | **12.603** | **13.781** |

前四行是互斥子项，predict 包含在事件循环内，均排除初始化。每种 Detail 生成 4,104 条调用记录，产生 7,912 个 Kernel 类事件。Fast 没有生成逐 Kernel 记录，仍执行 4 次 Batch 预测。Fast 的预测函数整体比 Detail + Midlayer 快约 65.9 倍，事件循环快约 10.6 倍。模拟时延方面，Fast 比 Midlayer 低 9.15%。没有真机对照，不能据此断定哪组更准，也不能把该倍率直接外推至 128 Cell。

## 4. 复现和检查

在仓库根目录执行。两次运行都使用新的输出目录，额外探针只作用于临时 WSL 工作副本。

```powershell
python fig9/run_wsl.py --fresh request --time-startup --time-selection --share-imports --compress-trace --ring 128 --bursts 8 --dynamic-pairs --output fig9/new_selection
python fig9/run_wsl.py --probe qwen8 --output fig9/new_qwen8
python fig9/compare_startup.py fig9/ring128_shared_light fig9/new_selection
python fig9/check_selection.py fig9/new_selection fig9/new_qwen8
```
