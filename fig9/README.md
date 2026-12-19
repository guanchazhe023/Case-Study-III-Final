# Fig. 9 单场景耗时分析

[主仿真器 Fast 优化与 128 Cell 容量实测](Fast主流程优化.md) · [结构化对照数据](fast_validation.json)

[128 Cell 选址开销与 Fast、Detail 算子估时对照](动态调度与Cell算子估时.md)

[128 Cell 配置解析与发布包校验优化实测](128Cell启动优化实测.md)

[128 Cell 启动耗时分解与重复校验分析](128Cell初始化分析.md)

[Fast 冷启动优化与 128 Cell 两小时验证](冷启动与多Cell验证.md) · [进程树内存曲线](process_memory.html)

[Fast 动态卫星网络冷启动与 QoS 饼图](orion_request/README.md) 使用独立双星合成场景，包含从零生成 SGP4 轨道和链路快照。

[Fast 与 Detail 对照及初始化实测](模式与初始化实测.md) 包含单 Cell 的算子预测、通信事件、仿真时限和全天请求加载测试。

**754 请求的完整 5 分钟窗口**　[耗时与内存曲线](profile_754_light/profile.html) · [测量方法与复现命令](分段性能与内存.md)

**Fast 请求级重构** 的最新结果和复现命令见 [请求级时间线对照](请求级时间线对照.md)。下文是保留的批级实验记录。旧版把首 token 单独发回网关，比较时请区分计算完成和网关收到结果。

本次使用 [V1-Fast-w26 分支的 W41 提交](https://github.com/guanchazhe023/Case-Study-III-Final/commit/3254279f2361a45ffc89551924eb9478ece81614)。历史基准来自该提交的独立 git archive。新版运行器将工作区引擎改动覆盖到隔离副本，原生调度环境来自本机 AsterMind WSL。重构接口与双星 PP 见 [Cell 进程与统一时间线](Cell进程与统一时间线.md)。

## 计时结果

本表各轮均关闭了 W41 可选的整批计算估算缓存。短样本总时间由 **170.91 s 降至 104.14 s**，少 66.77 s，约 39.1%。每组仅跑一次，先后顺序和系统缓存会影响时间。三轮均完成 168 个请求、47,442 个输出 token。请求状态、决策、传输、计算完成和通信事件五类 SHA-256 全部一致，批数、KV 命中和峰值也通过对照。

| 运行 | 导入与配置 s | 初始化 s | 在线 s | 汇总与关闭 s | 总计 s |
|---|---:|---:|---:|---:|---:|
| [默认离线 Fast](results/base.json) | 0.66 | 126.35 | 12.31 | 31.58 | 170.91 |
| [仅在线开 cProfile](results/sample.json) | 0.43 | 120.46 | 15.97 | 25.59 | 162.45 |
| [元数据复用、并行关闭](results/lifecycle.json) | 2.41 | 81.85 | 11.36 | 8.52 | 104.14 |

默认初始化和关闭占 92.4%。每个 Cell 启动独立进程，使用各自的临时缓存目录。组合实验从首批 4 个进程产生的 K3 模型元数据中取一份，预填到后续 12 个 Cell 各自的目录。vLLM 仍校验模块哈希，调度状态与 KV 均独立。用 8 个线程关闭各 Cell。组合实验提前导入了调度器模块，比较启动时应合计导入和初始化。

上述三轮未改在线逻辑，在线差异 0.95 s 按运行波动看待。主要收益来自固定成本，不能把总耗时降幅套用到 24 h。早先的 cache.json 和 tuned.json 仅保留作历史记录，不参与当前复测。W41 内部的 FFN 局部函数缓存、通信复用与原生 KV 状态仍保留。若将新能耗活动量添加在 FFN 函数内，需要保证函数命中时仍逐批记账。

## 测了什么

- 参照投稿稿件第 10 页 Fig. 9 和附件 README 的正常能源组，取 WildChat 1×、H200、Round Robin。使用新仓库 examples/L3_Quick_Start 里 300 s 的请求样本，共 168 条、115 个会话。保留到达时间、输入输出长度、会话和父上下文。该样本与论文整天 trace 的对应关系未经验证。
- 16 Cell，每 Cell 两颗卫星，每星 8 张 H200，Kimi-K3，PP2 × TP8，最大并发 64，模型上下文 8192，批预算 16384，MoE 种子 0。使用 vLLM 0.30 混合 KV 分配、Fast 本地历史、first_then_rest、无迁移。可用前缀实际命中为 0，不能由此评价 KV-only。
- 逐条按序号模 16 显式指定 Cell。配置内的 least_loaded_per_turn 用于允许本地历史，指定目的地后没有跨 Cell 排序开销。采用静态单地面端点，GSL 1 Gbps、2 ms，双星链路 1 Tbps、3336 ns，无共享争用。省略动态轨道、relay-shell、跨 Cell 转发和能源约束。因此不产生论文可用的 TTFT、goodput 或 SoC 结论。
- 主机为 Ryzen 9 7945HX，WSL2、Python 3.12、4 路并发初始化，线程库各 1 线程。WSL 镜像带 vLLM 发布清单，缺 Git 元数据。wsl_release.py 在临时副本中改用版本、提交、清单中各文件 SHA-256 和分支固定的 Python 包摘要校验。两个原生库来自 WSL 镜像，C/C++ 源码在忽略换行差异后与分支一致。耗时含校验，排除 WSL 启动、解包、结果哈希和写盘。

## 在线回放

默认回放 47,494 批，约 259 µs/批。默认主进程 CPU 时间 7.82 s，墙钟 12.31 s。单独一次 cProfile 增至 15.97 s，下表为该次主进程的累计耗时，占比分母是 15.97 s。父子函数有包含关系。

| 调用 | 累计秒 | 占比 | 说明 |
|---|---:|---:|---|
| VLLM030SchedulerProcess._rpc | 6.421 | 40.2% | 包含调度子进程响应等待和本地快照处理 |
| 其中 select.poll | 3.499 | 21.9% | 48,570 次等待，已包含在接收路径内 |
| FastModeExecutor.prepare_batch | 2.281 | 14.3% | 整理已组好的批次并调用计算预测 |
| 其中 Predictor.estimate | 2.039 | 12.8% | 整个计算预测函数，含 KDA、MLA、FFN 和各阶段汇总，内部使用 Roofline |
| FastModeExecutor._price | 1.920 | 12.0% | 通信估时，静态链路下有 47,477 批标记为 reused |

两层函数各调用 47,494 次。去掉内层后外层仅用 0.242 s（1.5%），包括生成每条请求的 phase、query、history、replica、logits 等字段。组批发生在更早的 plan_step 中，没有重复预测。12.8% 是整个 estimate 的耗时，不能单独归到 Roofline 公式上。

## 原 W41 的时间线与进程

本例为 colocated、DP1。主进程运行离散事件循环，16 个 vLLM CPU 子进程各自保存一个 Cell 的请求队列、原生组批器和 KV 分配状态。PP2 和 TP8 是仿真参数，不需要按 GPU 数启动进程。启动时并行初始化的 4 个线程和退出时的 8 个线程都不负责推进仿真时钟。

1. 主进程按到达时间回放请求，在 [admit_request](../astermind/engine/policies/admission.py) 中选 Cell 并模拟上传。本例通过请求字段固定了轮转目的地。
2. 输入就绪后，[ServingScheduler._dispatch](../astermind/engine/compute/serving.py) 调用 plan_step。对应 Cell 的 [vLLM 子进程](../astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py) 返回本步调度结果。
3. 主进程在 [FastModeExecutor](../astermind/engine/compute/fast_mode/executor.py) 计算本步耗时。静态链路下，将当前时间加计算和通信时长得到结束时间，向全局事件队列登记完成事件。其他 Cell 可在这段模拟时间内开始或完成各自的批次。
4. 时间线取最早的事件处理。在完成事件处更新请求、KV 和输出，继续调度。没有固定步长的全局汇报或等待全部 Cell 同步。若 [AdmissionFence](../astermind/engine/compute/fast_mode/continuation.py) 能保证这一步期间没有新请求进入该 Cell，且满足连续 decode 等条件，允许提前发送完成和续排命令，在结束事件处才消费结果。

W41 已配对 47,106 步，提前发起 46,839 步。不能把 190,664 次 _rpc 调用都当成独立跨进程往返，也不能把等待都算成 IPC 传输。长任务建议对子进程 plan_step、complete_step、KV 处理及编解码分别计时，先在连续高负载窗口复核。以这一样本的每批成本粗算，每百万批约 259 秒。整日批数受负载、并批、调度和能源状态影响，不能按 300 秒等比例推算。

## 重构后的对照

[最终 16 Cell 回放](verified/cell.json) 采用同一 300 秒样本和静态独占链路，全部 47,494 批均由各自的 vLLM 子进程完成组批、计算与通信估时。168 个请求和 47,442 个输出 token 全部完成。五类输出哈希、逻辑批数、KV 命中和峰值与原 W41 一致。消息按发送的命令计数，合并续排算一次。

| 命令 | 次数 |
|---|---:|
| 请求进入 Cell | 168 |
| 单独开始 | 388 |
| 结束并续排 | 47,106 |
| 单独结束 | 388 |
| 收尾读取 KV | 16 |

最终复测在线 12.29 秒、主进程 CPU 5.77 秒、总计 92.73 秒。[上一轮](cell_network/cell.json) 在线 14.46 秒、总计 103.36 秒。进程启动时有其他小型测试运行，不能从单次墙钟判定加速。此表未启用 ISLSim 和争用。检验 ISLSim 的测试使用另外的双星短样本。

## 测试范围

### 为什么两个场景的加速比相差这么大

这里的在线耗时是执行 `sim.run()` 的实际墙钟时间，包含首次绑定 Cell 计算和通信路径，单独列出的进程初始化与收尾不计入。时间线事件数来自 `summary.omitted_rows.event_log`。离线模式仅计数，不保存事件全文。

| 对照 | Batch 数 | 对照事件数 | Cell 事件数 | 对照在线秒 | Cell 在线秒 |
|---|---:|---:|---:|---:|---:|
| [16 Cell 固定带宽，W41](verified/base.json) → [重构版](verified/cell.json) | 47,494 | 50,855 | 50,855 | 12.313 | 12.293 |
| [双星 ISLSim，逐事件 Engine](optical/ref.json) → [重构版，合并星内阶段](optical/cell.json) | 4 | 144,729 | 325 | 9.969 | 0.219 |

第一行的 W41 在无争用时已把计算与通信时长相加，每批在时间线登记一次完成。47,477 批复用了通信估时路径，其余 17 批单独估时。用户关闭的整批计算估算缓存始终未开启。重构后每批估时交给 Cell，主进程 CPU 从 7.82 秒降到 5.77 秒，仍要等待调度、估时和进程间返回。两次墙钟差约 0.16%，不足以证明加速。

第二行两边都用重构后的共享分配器。Engine 逐事件推进星内集合通信，Cell 离线模式将两次跨星传输之间的私有计算和星内通信合并。只有外部流到达对应的仿真时刻，才开始参与全网分配。减少的主要是星内事件。两组的输入、批数、网络模型和对照版本都不同，不能把第二行的倍率套到第一行。

### 同一输入分开验证进程位置和事件合并

另取前两条请求，均分配到同一个双星 Cell，各保留两个输出 token。固定 1 Tbps、3336 ns 的星间链路，均不加载光学模型。在同一份工作区代码中用 `fast_link_contention` 切换共享分配。每个配置单次运行，计时包括首次通信路径绑定。用 [compare_ablation.py](compare_ablation.py) 在每个网络模式内分别校验请求、决策、传输、计算完成和 KV 数据。开启争用的三次运行还比较外部流的准入时间、路径及字节预算。

| 链路竞争 | 估时位置与星内事件处理 | 4 批在线秒 | 时间线事件 |
|---|---|---:|---:|
| 关 | [Engine 按批](ablation/isolated_engine.json) | 0.042 | 45 |
| 关 | [Cell 按批](ablation/isolated_cell.json) | 0.100 | 45 |
| 开 | [Engine 逐事件](ablation/shared_engine.json) | 9.791 | 144,729 |
| 开 | [Cell 逐事件](ablation/shared_full.json) | 9.245 | 144,729 |
| 开 | [Cell 合并星内阶段](ablation/shared_cell.json) | 0.197 | 325 |

后三行均有 70 次外部流准入，30 次分配更新，峰值 8 条活跃流。单独移动估时进程时，事件数保持不变。对同一 Cell 关闭和开启星内合并，事件数相差 144,404。这里 4 批的绝对用时受启动后首次执行影响，不能按批数直接外推。

### 时间线上有哪些事件

计数对象是 [GlobalTimeline](../astermind/engine/timeline.py) 实际执行的回调。每个回调都有模拟时刻、优先级、序号和名称，同一时刻可以有多个回调。进程间消息、通信诊断记录和 GPU kernel 数各自另计。下面用独立的 `--count-events` 复测核对各项总数。三列的请求、决策、传输、计算完成和通信事件哈希均与各自未加计数器的运行一致。

| 回调名 | 含义 | [16 Cell 无争用](events_static/cell.json) | [双星逐事件](events_optical/ref.json) | [双星合并后](events_optical/cell.json) |
|---|---|---:|---:|---:|
| arrival | 回放请求到达 | 168 | 2 | 2 |
| batch:dispatch | 唤醒初次组批，连续批次可直接续排 | 168 | 2 | 2 |
| cell:fast-mode-complete | 按整批估时登记的完成回调 | 47,494 | 0 | 0 |
| cell:roofline-stage | 推进一个计算阶段 | 0 | 748 | 0 |
| cell:local | 一段合并后的本地执行结束 | 0 | 0 | 12 |
| comm:intra_complete | 一次星内点对点传输完成 | 0 | 125,692 | 0 |
| comm:collective_started | 集合通信启动开销结束，进入首轮 | 0 | 1,132 | 0 |
| comm:event | 通信轮次间的推进回调 | 0 | 15,776 | 64 |
| comm:submit_transfer | 提交请求输入或输出传输 | 504 | 6 | 6 |
| comm:admit | 流开始占用路径资源 | 504 | 70 | 70 |
| comm:admission_rebalance | 同刻新流准入后的统一重分配 | 504 | 14 | 14 |
| comm:serialization_complete | 序列化完成检查与速率更新 | 504 | 14 | 14 |
| comm:arrival | 传播结束，数据到达 | 504 | 70 | 70 |
| comm:deadline | 期限检查，已完成的任务直接返回 | 504 | 1,202 | 70 |
| comm:network_frame | 网络状态帧边界检查 | 1 | 1 | 1 |
| **总计** | | **50,855** | **144,729** | **325** |

- Fig. 9 样本使用 first_then_rest。每个请求 1 次上传、1 次首 token 下发和 1 次剩余 token 下发，共 504 次。总数为 47,494 + 168 × 2 + 504 × 6 + 1。历史 W41 的总数为 50,855，表内分项来自新版复测。
- 这组 K3 的 [RankProgram](../astermind/engine/compute/fast_mode/communication.py) 每批有 279 次 All-Reduce，包括嵌入 1 次、首层 2 次及其余 92 层各 3 次。TP8 的显式 Ring All-Reduce 有 14 轮，每轮 8 个点对点完成回调。再加 3 次 All-Gather 和 1 次输入广播，4 批合计 4 × (279 × 14 × 8 + 3 × 7 × 8 + 7) = 125,692。
- 双星共享模式每批 PP 发送 hidden states 和 residual，每类 8 个 rank 各发送一次。4 × 2 × 8 = 64 次跨星发送，加 2 条请求的 6 次输入输出，共 70 次外部流准入。合并后每批保留 3 段本地执行和 2 组 PP 发送。通信诊断中的 30 次速率分配还包括完成等其他触发点，和单独的 14 次准入重分配回调口径不同。

### 双星 ISLSim 样本

双星 K3 使用固定 1 km 光链路和仓库内 ISLSim 默认参数，PP2 × TP8，2 条请求各生成 2 个 token。保留请求到达时间，关闭整批计算估算缓存。两次测量都只统计在线阶段。

| 4 批短样本 | 在线墙钟 s | 主进程 CPU s | 外部流进入次数 | 分配更新 | 峰值活跃流 |
|---|---:|---:|---:|---:|---:|
| [Engine 逐事件](optical/ref.json) | 9.969 | 9.963 | 70 | 30 | 8 |
| [Cell 合并星内阶段](optical/cell.json) | 0.219 | 0.034 | 70 | 30 | 8 |

对照两轮均使用本次接通的共享分配器。请求、决策、传输、计算完成四类结果相同。外部流按进入时刻、路径和字节预算生成的 external_sha256 一致。合并星内事件改变了内部事件序号及数量，故原始 communication_events 哈希不同。子进程收到 2 条入队、4 条开始、4 条结束和 1 条收尾查询。此处没有逐 PP 进程通信。样本很小，不能据此估计完整实验耗时。

原始 W41 和工作区均在相同 WSL 镜像下测试。原 Fast 测试 41 项通过，重构版 46 项通过。新增覆盖组批与预测、普通与合并命令、无轮询查询、严格部署和共享光链路。共享带宽测试让 1000 字节的请求流先发出，再在 200 ns 时加入 500 字节的 PP 流。8 Gbps 链路上的实际速率先为 8，再为 4 + 4，最后恢复为 8，传输结束后占用清零。

另选 104 项运行时测试。两版的 unittest 输出均为 8 次断言失败、3 次错误，含子测试。失败项和异常文本一致。涉及跨 SU 集合通信、路由策略与旧的 optical_photon_budget 配置。这些测试仍返回非零退出码。对照用 `--baseline-test`，当前工作区用 `--test`。未修改这些测试的预期或原有路由算法。

## 后续实验

1. 先补齐 24 h trace、原轨道和调度打分脚本。W41 的 FAST_MODE_HARDWARE 没有 B300，复现两档硬件前需补硬件参数与显存校验。K3 混合 KV 与旧固定 27 KiB/token 口径也要单独对齐。
2. 按能耗讨论的思路，在 Detail 中分别统计矩阵、向量、padding、分层访存与互联活动量，校验后供 Fast 批级估算复用。缓存可以复用活动量，每次执行仍要按当前时间、功率状态和电池状态记账。先做单批和连续负载的能量守恒对照，再开展搜索。
3. 按附件候选数量，40 个场景共 20×6 + 20×26 = 640 个候选运行，另有四种 baseline，完全相同的配置和输入去重。可用覆盖日照、阴影、峰谷负载的连续窗口初筛，保留热身和 SoC 历史，再对入围权重和所有基线做整日验证。若需声称全网格最优，仍须跑完整网格。
4. 冻结以 SLO goodput 优先、平均 E2E 次之的选择规则。把各单项策略和 Round Robin 独立列出，报告持平和落后场景。将基线纳入选优只能保证同一评估集上的最优目标不劣，不能保证融合策略严格获胜。建议增设独立验证日。

## 复测

从仓库根目录运行以下命令，输出目录须为新目录。运行器在本机 WSL 的独立临时目录依次执行四轮，均关闭整批计算估算缓存。后两轮在临时源码中用 prepare_probe.py 增加仅本进程内的 K3 元数据复用。并行关闭仅在 sim.run() 和 summary.report() 完成之后执行。

```powershell
python fig9/run_wsl.py --baseline-test
python fig9/run_wsl.py --test
python fig9/run_wsl.py --detail
python fig9/run_wsl.py --optical --output fig9/repeat_optical
python fig9/run_wsl.py --ablation --output fig9/repeat_ablation
# 单独统计事件种类，避免计数开销影响计时对照
python fig9/run_wsl.py --optical --count-events --output fig9/repeat_events_optical
python fig9/run_wsl.py --cell-only --count-events --output fig9/repeat_events_static
# 只跑新版，并和历史基准比较
python fig9/run_wsl.py --cell-only --output fig9/repeat_cell
# 重新执行全部四轮
python fig9/run_wsl.py --output fig9/repeat
Set-Location fig9/repeat
python ../compare.py
```

汇总文件保留配置、请求输入及五类输出摘要。compare.py 同时检查完成数、输出 token、批计数、KV 命中与峰值，详细函数表见 [sample.txt](results/sample.txt)。
