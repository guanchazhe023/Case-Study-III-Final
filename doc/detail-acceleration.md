# 从 Detail 逐算子执行开始加速

## 当前契约

提交 `05550d1` 保存了旧 Fast 与原 Detail。本版用 `compute_mode="fast_mode"` 启用由 Detail Midlayer 派生的编译执行路径，配置中省略 `detail_prediction_method`。对照组使用 `compute_mode="detail_mode"` 和 `detail_prediction_method="midlayer"`。Detail 原有的逐算子 Roofline 选项仍可使用。旧 Fast 层级公式、独立执行器、固定通信表达式、Batch 结果缓存已移除。

比较入口时应保持同一模型、设备、并行、vLLM 版本、KV、路由和回传设置。旧场景的 vLLM 0.30 原生会话、离线拓扑与统计功能保留。原 Fast 专用的 `fast_roofline` 效率参数不再用于估时。普通网络与 Detail 使用同一个共享链路分配器，显式的离线轨道帧仍按原帧语义传输。逐批返回选 `by_batch`，整请求返回选 `on_completion`。后者无法从一次收包得到流式 TPOT。

结果中的 `provenance.requested_compute_mode` 记录用户入口，`provenance.compute_mode` 记录实际执行模式，`provenance.compute_modes` 列出各 Cell 的预测方法。旧的整机性能数字只适用于历史版本。

## Fast 请求级算子执行

Fast 在 Cell 内用 Midlayer 校准各算子的服务时间，后续在近似形状上复用或修正这些服务时间。**这条路径有近似误差。** 每批按依赖图重新求完成时间，不保存整批延迟。Detail 仍按原有方法运行。两者都保留 vLLM 的调度和 KV 管理。

1. [OperatorPrograms](../astermind/engine/compute/fast_mode/programs.py) 只在私有请求级 Cell 中启用。按池、阶段、DP rank、查询长度、KV 长度区间及显式输入区分样本。首次遇到新形状时，从实际执行图和硬件预测取得各算子的服务时间。同 rank、同资源、同算子描述及 FA3 伴随算子描述的重复层允许共享校准值，忽略部分来源标识差异。
2. [RowProfiles](../astermind/engine/compute/fast_mode/geometry.py) 对纯长度输入、同星稠密模型的相邻预填充长度做局部估算。按每行和整批的 16、128 对齐状态隔离样本。保留启动开销，普通半精度 GEMM 按硬件 Roofline 比例修正，Attention 按因果查询键对数修正，其他随行数变化的服务按行数修正。针对单星稠密模型纯 Decode，若所有行的 KV 长度均超过 512 且有标准 FlashAttention Decode 算子，按当前 KV 总量调整每个主 Attention 算子的可变耗时。组合与启动开销保持不变。其他路径的 KV 长度在同一区间内仍可能产生误差。
3. 对支持的 MoE，每步按当前路由种子和步号计算专家负载。只在相同分片的局部负载分布匹配时复用对应的专家服务。遇到新负载时，可用原生 Fused MoE 预测器单独重算受影响的算子。动态流量矩阵、特殊 FP8、抢占、KV 换入换出、显式模型输入、主机时序等不满足模板条件时，重新生成计划或转回原生执行。
4. 安装时可执行 `python -m astermind.common.build_native`。同星图由 C 或 Python 按拓扑顺序逐算子求解。跨星图只保存消息描述和依赖，在前驱实际结束时提交给共享通信模块。网络完成回调解锁后继。全局请求、KV 和集合通信使用同一个链路分配器。跨星服务时间不进入设备算子样本。

通过 `measurement.request_execution` 查看 `fast_program_hits`、`fast_program_misses`、`fast_program_bypass`、`fast_row_projections`、`fast_decode_projections`、`fast_expert_rebinds`、`fast_native_graphs`、`fast_operator_calls` 和 `fast_isl_plans`。统计未发生的项目可以省略。设备样本只在本次仿真的 Cell 内有效。大量新形状、动态专家或跨星回调可能显著增加耗时。

### Fast 跨星执行与带宽竞争

[Cell](../astermind/engine/compute/fast_mode/relay.py) 将本地前驱、设备串行约束和尾部计算转为跨星算子之间的时间依赖。Engine 按就绪顺序释放这些算子。同一时刻可能竞争的分支保留独立释放和完成事件。请求上传、结果回传、KV 和集合通信共用当前网络帧和带宽分配器。

- [空闲窗口](../astermind/engine/compute/fast_mode/idle_windows.py) 只记录由共享分配器实际处理、期间没有外部事件介入的通信算子。记录包含算子内部各条流的分配过程，限定在当前路由和网络帧。其他流在用、帧变化、后续事件可能干扰时，交回实时分配器。
- [顺序执行](../astermind/engine/compute/fast_mode/ordered_waves.py) 要求相邻跨星算子之间存在依赖。每次重新计算各算子的开始和结束时刻，检查其他前驱与本地尾部。事件记录按需展开，保留原来的任务标识和时序。
- [连续执行](../astermind/engine/compute/fast_mode/grants.py) 只适用于 `first_then_rest` 或 `on_completion`，且当前仅有一个可推进的 Cell。Engine 限定下一外部事件、网络帧结束和仿真终点中最早的时刻。Cell 最多连续执行 128 次已验证的通信图，遇到首 token、请求完成、新计划或无法严格早于边界结束时停止。Engine 复算时间并核对网络状态。逐批回传仍走逐次交互。

通过 `measurement.request_execution` 中的 `worker_calls` 查看进程交互次数，`isl_operations` 和 `isolated_isl_operations` 分别统计跨星算子总量和空闲窗口内加速的算子数，`granted_isl_programs` 统计连续执行的图数。算子数与图数不能相加。可运行 `python -m unittest tests.unit.runtime.test_fast_relay` 检查依赖、带宽竞争和边界。

### 单次冷启动

对使用同一已支持模型文件、原生 vLLM 0.30、同置部署且 DP 为 1 的 Fast Cell，Linux 默认在本次仿真内预加载 CPU 依赖。无前缀缓存的显式 vLLM 0.30 配置也可使用。调度器配置、模型内容、内存预算、会话标记和流水线分区匹配时才派生空调度器。每个子进程自行处理队列和 KV。仿真关闭时回收预加载进程和临时模型信息。使用 `share_cpu_imports=False` 可关闭进程派生，使用 `preinspect_model=False` 可关闭预检查。

多 Cell 在请求回放前按 `cell_init_workers` 的并发上限绑定各自的计算器，所有绑定完成后才开始回放。比较时应把创建仿真对象、绑定与入队、回放、收尾分别计时。与 `eb16464` 相比，`a20cec8` 在本机 WSL 的单 Cell Qwen3-8B、H200 TP2、512 输入和 64 输出测试中，初始化墙钟时间由 44.92 秒变为 13.28 秒，峰值进程树 PSS 由 1123 MiB 变为 837 MiB。16 Cell、ShareChat 首 120 秒测试的绑定与入队时间由 7.06 秒变为 2.51 秒，两次的请求明细与 QoS 完全一致。测试环境存在负载波动，不将回放速度差异归因于启动优化。

在进程派生前加载模型追踪代码和通信模块，同时按唯一硬件文件路径预解析 YAML。子进程重新读取文件并按实际内容查找解析结果，随后通过 HWSpec 深拷贝、校验，建立独立的硬件状态。对 128 Cell 的同一 120 秒窗口，绑定与入队降至 0.98 秒，峰值进程树 PSS 从 10.93 GiB 降至 4.71 GiB。优化前发生换页，墙钟时间受内存压力影响。该短窗口只有 5 个 Cell 接收了请求。

### 未命中时的执行流程

1. 每个 Cell 从首次出现的批次建立[算子模板](../astermind/engine/compute/fast_mode/lowering.py)。按槽位查找上一批的静态参数，必须同时匹配原生算子描述和硬件。每批重新绑定请求、依赖、KV 和访存。槽位未命中时调用原生构建逻辑。
2. [FastPlans](../astermind/engine/compute/fast_mode/plans.py) 保存最近四种执行结构。每批对同组未绑定访存的算子重新检查等价性，按原生预测器的等价条件复用本批的值。FA3 和绑定访存的算子按当前输入走原生预测。保留 Uni³Sim 自带的预测复用机制，不保存 Batch 时间。
3. 模板保存重复块、回边、资源串行边和依赖顺序。同星独占资源按原有次序计算前驱结束时间的最大值，再加当前算子时间。请求模式下的 Cell 只发布整批完成事件。跨星图仍在前驱完成时逐次释放 ISL 操作，实时读取网络状态。带主机时序、特殊 FP8 分阶段算子、显式流量矩阵等情形保留原生执行，需共享带宽日历时保留原生时间线。

请求模式下可查看 `measurement.request_execution` 的 `fast_plan_builds`、`fast_plan_hits`、`fast_grouped_calls`、`fast_compact_plans`、`fast_isl_plans` 和 `fast_fallbacks`。未发生的计数可省略。模板仅随本次仿真的 Cell 存活。用 `python -m unittest tests.unit.runtime.test_fast_compiled` 逐项核对原生预测和依赖。

### Fast 校准内存

Fast 请求级路径的校准只保留有限数量的未绑定算子描述和按算子记录的标量服务时间。带访存绑定的算子在校准时直接使用原生预测公式，避免在预测完成后把完整访存树作为查找键保存。Detail 与 Fast 的原生回退保留原有预测逻辑。

本机 WSL 实验使用 128 Cell 单星 TP2、Qwen3-8B、H200 和 ShareChat 工作日 1× 前 600 秒。724 条请求全部完成，实际使用 18 个 Cell。653,640 批中有 812 批需要校准，回放 224.01 秒，含初始化和收尾 258.16 秒，分别为 0.343 和 0.395 ms/批。进程树峰值 PSS 为 5.57 GiB。校准内存改动前后的请求与 QoS 文件逐字节相同。此吞吐量只对应当前负载，包含大量实时星间传输或频繁出现未见过的形状时应单独测量。

### Fast 精度与速度复查

- `python -m tests.scripts.check_operator_programs` 对比独立 Midlayer 与 Fast，增加 `--project` 可检查未见过的预填充长度和对齐边界。用 `--model`、`--hardware`、`--tp`、`--pp`、`--ep` 切换配置。报告分开列出校准时间、目标时间及是否复用。样本误差按单批服务时间计算，10% 为测试目标，不保证任意负载的分位数误差。
- 速度按回放墙钟时间除以实际执行批次数计算。另报含初始化的总墙钟时间。多 Cell 同时运行时，全局墙钟均值反映吞吐量，不能当作单个 Cell 的单批执行耗时。复测时保留原始请求时间、通信配置和回传方式。

## Detail 中一个 Batch 如何得到时间

1. vLLM 按到达请求和 KV 状态产生 ScheduleStep。Cell 通过 [DetailCompute.predict](../astermind/engine/compute/cell_compute.py) 将它展开为 KernelPlan。算子带有 rank、形状、内存访问、传输描述和依赖。
2. [predict_device_plan](../astermind/engine/compute/cell_compute.py) 根据每个通信节点的参与 rank 和实际卫星位置确定是否跨星。计算、访存和同星通信均走 Uni³Sim 的 [predict_kernel_plan](../astermind/engine/compute/upstream/src/serving/kernel_lowering/kernel_predict.py)。如果没有跨星节点，直接使用 Uni³Sim 的 build_execution_timeline 确定各次执行的时间区间及整张图的时长。
3. 有跨星节点时，[RuntimeBatchExecutor](../astermind/engine/compute/batch_executor.py) 依照依赖和资源约束推进执行图。跨星节点在前驱完成后才提交给 Engine 的共享 ISLsim，完成回调解锁后继。该节点不再计入 Uni³Sim 的本地通信预测。跨星输入分发在设备图之前处理。WideEP 依本批专家路由生成流量矩阵。仅在跨进程传输整个批次时使用 TimedPlan。
4. 无额外主机启动约束时，节点在最后一个前驱完成后就绪。A、B 无依赖，分别耗时 3 ns、7 ns，C 依赖两者且耗时 3 ns。若 A、B 使用不同资源，结束时间为 10 ns。若它们争用同一串行资源，结束时间为 13 ns。输入广播可能早于图开始，完整 Batch 时间应从调度开始算到最后节点结束。存在启动间隔和主机就绪时间时仍执行完整约束。

## 版本对照与验证范围

V1 技术报告第 10 页表 2 的每个勾表示至少一个可运行配置。硬件、模型、并行组合和具体预测方法要一起记录。当前实现沿用各组合原有的 Midlayer 或 Roofline 支持范围，保留 HBM 和执行后端的校验。

Detail 的 Midlayer 基准是本机独立 Uni³Sim `ec4c797f3009f918b21df66555118e39430b8e46`。源版本和 V1 适配文件清单见 [snapshot](../astermind/engine/compute/upstream/.orbitserve_snapshot.json)。更新已有 Linux 部署时需在仓库根目录运行 `python -m astermind.common.build_native`，以重新编译接口已变化的 LRU 访存库。

下表为 H200 同星设备执行图的仿真时长，单位为毫秒，不含请求传输。Qwen3-8B 使用 TP2、PP2、TP2×PP2，Qwen3-30B-A3B 使用 TP2×EP2。每组测试一次 2 Token Prefill 和一次已有 2 Token 的单步 Decode。MoE 对照固定路由种子 42、步骤标识和输入。

| 部署 | 迁移前 Detail 的 Prefill / Decode | 当前 Detail 与独立 Uni³Sim 的 Prefill / Decode |
|---|---:|---:|
| TP2 | 2.197819 / 2.195235 | 2.281062 / 2.275609 |
| PP2 | 3.632506 / 3.629110 | 3.716702 / 3.710438 |
| TP2×PP2 | 2.198817 / 2.196175 | 2.282334 / 2.276823 |
| TP2×EP2 | 1.757659 / 1.457983 | 2.459652 / 2.094414 |

两个进程各自构图后，7,816 个 Kernel 的预测总时间（包含 508 个通信节点）和 8 个 DAG 时长逐项相等。迁移前的差异集中在 FlashAttention、FA3 元数据准备和 Fused MoE。H200 FA3 GQA 路径保留提交、初始 Q/K 就绪、初始 Metadata、参数读取和 KV 满空通知的原生处理。各项可能重叠，不能手工相加。其他硬件和算子按各自的原生预测器处理。

用 `python -m pytest tests/unit/runtime/test_detail_uni3sim.py` 检查同星时长、FA3 分项和 TP 同星、PP 跨星的分界。运行 `python fig9/run_wsl.py --detail` 可复查 Engine 和 Cell 执行路径。`tests/scripts/run_supported_compute.py` 检查支持矩阵和通信绑定。矩阵可运行性不代表所有组合均与独立版逐项对照过。

## 优化顺序（统一分发前的历史基线）

下表来自 Qwen3-8B、H200 TP2、512 输入和 32 输出的单 Cell 实测。占比以 16.844 秒回放为分母。表中范围存在包含关系，不应累加为预期收益。

| 顺序 | 处理对象 | 当前耗时 | 做法与边界 |
|---|---|---:|---|
| 1 | 算子预测外围 | 4.736 秒，约 28.1% | 先拆出输入绑定、规范化、分组和查找的互斥计时。将固定硬件、dtype、布局和算子属性放在初始化阶段。每批仍计算变化的访存描述和形状。 |
| 2 | KernelPlan 生成 | 4.107 秒，约 24.4% | 统计已有模板命中与失效原因。按模型、硬件、并行布局及执行路径复用不变的节点和依赖。混合批、分块预填充、动态专家路由和动态控制流必须重新绑定，结构不匹配就完整构图。 |
| 3 | 依赖解析与计划组织 | 1.494 秒，约 8.9% | 在结构一致时复用前驱、后继、资源编号和重复层展开顺序。只为本批创建可变计数和时间。保留同一 tick 的优先级与插入顺序。 |
| 4 | 通信计划准备 | 1.192 秒，约 7.1% | 只提前解析稳定的参与 rank、设备映射和通信类型。每批更新字节数、专家流量矩阵。路径变化、可用带宽与竞争均在释放时处理。 |

设备预测入口合计 8.953 秒，其中底层通用预测函数约 4.216 秒。先处理外围和构图，避免改变 GEMM、Attention、KV 及向量计算的预测公式。不启用旧 Fast 的 Batch 结果缓存。

## 已执行的第一项小改动

对未配置主机启动时序的运行，图内所有节点共享相同的主机就绪时刻，且启动间隔为零。复用这两个字段，并在最后一个前驱完成时直接按当前 tick 入队，省去逐节点构造零时间和重新遍历前驱。保留原始逐算子记录及调度事件。

在同一个 Qwen3-8B TP2 Decode 批次上，固定预测结果，交替执行新旧图调度各 16 次，前两次预热，计时区间关闭自动循环垃圾回收。1,026 个逻辑节点的完整记录一致。图执行线程 CPU 中位数从 10.961 ms 到 7.092 ms，降低约 35.3%。计时不含 vLLM、KernelPlan 生成和设备预测。独立整段运行中该项墙钟耗时波动明显，不能据此推断回放加速比例。

## 精确执行阶段的历史验收条件

- `python fig9/run_wsl.py --detail` 对照 Engine、Cell 批次模式、Cell 请求模式以及 Fast 编译执行路径。`python fig9/run_wsl.py --test-fast` 覆盖离线调度、KV、通信、并行节点合流、同资源串行与启动检查。
- 保留同一时间粒度下的批次构成、逐算子预测值、执行顺序、起止整数 tick 和通信事件。请求级测试核对选址、首 token、计算完成、输出到达、TTFT、TPOT、E2E。允许改变墙钟耗时，仿真时刻必须精确相同。
- 当前核验包含 Qwen3-4B、Qwen3-8B，单星 TP2 和双星 PP2。之后每项优化需扩展到多模型、异构硬件、EP、混合批次、不同长度及链路竞争。未验证的动态结构保留完整 Detail 路径。
