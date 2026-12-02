# Case Study III Final 的 Kimi K3 验收

## 128 Cell 全天最近距离复跑

服务器正式运行使用 `combined-v14`，每个双星 H200 Cell 为 TP8×PP2，最多并发 64 条请求。5× ShareChat 输入覆盖 24 小时，观察到第 26 小时。接纳的 1,959,130 条请求全部回传，另有 5 条上下文超限拒收。服务器进程耗时 26 小时 05 分 29 秒，在线平均 0.943 ms/批。

按本文复现小节准备 Linux CPU 环境、AsterMind 验证快照和 vLLM 0.30.0。从仓库根目录运行。环境变量 `OFFLINE` 指向包含 `manifest.json` 的 128 Cell 离线路由目录，`ASP128_SCENARIO` 和 `ASP128_COMPUTE` 分别指向部署和物理配置 JSON，`TRACE` 指向已有的全天 5× ShareChat JSONL，`RESULTS` 指向输出目录。部署配置、路由和轨迹准备脚本位于本目录的 `k3_asp128_paper_build.py`、`k3_asp128_route_build.py` 和 `k3_sharechat_input.py`。这些脚本需要对应的源输入。

```bash
export ORBITServe_K3_SHARED_TRANSPORT=direct
export ORBITServe_K3_SHARED_STATE=1
export ORBITServe_K3_HISTORY_HASH_CACHE=1
export ORBITServe_K3_SHARED_DECODE_QUOTES=1
export ORBITServe_K3_LOCAL_SCHEDULER=1
export ORBITServe_K3_DECODE_TEMPLATE=1
export ORBITServe_K3_PREPARED_COUNTS=1
export ORBITServe_K3_COMPACT_PLACEHOLDERS=1
export ORBITServe_K3_OMIT_WORKER_TOKEN_COPIES=1
export ORBITServe_K3_INCREMENTAL_HASH=1
unset ORBITServe_K3_INCREMENTAL_KV

python replay/k3_replay.py --upstream "$ORBITSERVE_MIDLAYER_ROOT" \
  --offline "$OFFLINE" --asp-deployment "$ASP128_SCENARIO" --compute-physical "$ASP128_COMPUTE" \
  --trace "$TRACE" --absolute-trace --offset 0 --cutoff 86400 --horizon 93600 \
  --reject-oversize --strategy nearest --shared-scheduler --compact-history --light-output \
  --count-only-observation --cached-selection --indexed-arrivals --cached-hardware-profile \
  --output "$RESULTS"
```

本分支包含后续的 `combined-v15-kv` 增量 KV 快路径。设置 `ORBITServe_K3_INCREMENTAL_KV=1` 后启用。此开关已做加权短窗和真实两轮 KV 对照。上面的全天回执使用关闭配置。

## 初版 K3 验收

本次以 Final `5c1b6ef` 为基线。K3 入口使用原来的网关请求、会话固定选 Cell、离线路由、逐跳转发、事件时间线和首 token／尾部回传流程。每个被选中的 Cell 取原四星 Ring 中相邻的两星做计算，第一颗星放 rank 0–7，第二颗星放 rank 8–15，网关回传从第二颗星出发。原离线拓扑保留四星和其他转发节点。配置固定 H200、TP8×PP2、DP1、SP1、EP off、独立带宽、文本同步前向，Pipeline 切分按模型配置为 `[0,47)`、`[47,93)`。

## 前向任务与复用条件

93 层中有 69 层 KDA 和 24 层 Gated MLA。首层使用 Dense FFN，其余 92 层使用 MoE。隐藏宽度 7,168，KDA 与 MLA 都有 96 个 head，即每个 TP rank 12 个。KDA head dimension 为 128，short convolution 长度 4。MLA 的 Q LoRA 宽 1,536，KV latent 宽 512，RoPE 64，no-RoPE 与 V 均为 128。MoE 把 hidden 投影至 3,584 维 routed latent，从 896 个专家选 16 个，另外运行 2 个共享专家。每个局部 KDA／MLA 层的投影、Attention、残差与 FFN 在混合批 source graph 按 rank 记录。

| 任务 | 一次报价需要的输入 | 同一批内的复用条件 |
| --- | --- | --- |
| KDA projection 和 recurrent update | BF16 投影的权重形状、本 rank 的 KDA head 数和 head dimension、批 token 数、decode token 数、prefill 的 64-token chunk 数及是否已有 recurrent state | KDA 层形状和各请求的上述状态一致。历史长度增加时，KDA 仍读固定大小的状态 |
| Gated MLA projection 与 attention | LoRA 压缩维度、RoPE/no-RoPE/value 的维度、local heads、各请求 query 和 computed tokens、prefill 或 decode | 只在同类 MLA 层复用。可见 Q×K 位置数和 KV 读量取决于历史。同样的 query 长度可以产生不同报价 |
| Dense FFN、路由和 MXFP4 MoE | 宽度、TP 分片、共享与路由专家数、top-k、token 数、权重精度 | Dense、MoE 分开。MoE 采用期望活跃专家数给权重读量报价，实际逐层路由可能不同 |
| Attention Residual | BF16 张量宽度、token 数、已完成 residual block 数、是否写块、是否带当前 delta、是否做输出归一化 | 按这组属性分桶。每 12 层形成一个 residual block。PP 入口和最后的 output AttnRes 各有自己的边界语义 |
| LM head 和 logits | 最后一个 stage 的有效 logits 行数、宽度和 TP 词表分片 | 按实际输出 logits 行数计时 |

`--reuse` 默认开启。完整计算报价的键保留每条调度记录的阶段、query、历史、DP rank 和有效 logits。FFN、AttnRes 的独立报价依其各自输入复用。通信报价依批 token 数、有效 logits 行数以及固定物理 Cell 的 rank 放置、链路、策略。只有相同静态配置的 Cell 共用报价。链路／策略变化、运行中已有流或观测边界附近回到原报价。所有缓存有容量上限。`--no-reuse` 关闭该入口新增的复用，保留上下游既有的分组 Roofline 和通信原公式。

## Detailed 对照

同一台服务器使用已存 `benchmark.py`、`cases.json` 和 Detailed 运行库。来自 validation 的 `live-mixed2` 是一条历史 111 token 的单步 decode，外加一条 512-token fresh prefill。K3 的 KV 地址由验证工具重建。真实 KV 分配另外验收。

- 逐 rank 核对通信操作、参与者和载荷字节，混合批的 source graph 与 decode 子批的 Detailed 执行各 298 项，Fast 的清单逐项一致。前一个 stage 每 rank 94 次 AttnRes，后一个 93 次，按关键输入分组完全一致。
- TP 星内包括 embedding 和每层 attention 输出的 all-reduce。普通 Dense FFN 对完整 hidden reduce，MoE 对 latent 和 shared 两路各 reduce。末段对 logits 做 TP all-gather。GLM 与 K3 共用同类集合通信、PP P2P 和物理计时器材，具体 TP 任务表和 PP payload 由 K3 决定。
- 层 46 结束后，有四个已完成的 AttnRes block。对 513 token，每个 `r → r+8` lane 传 `hidden_states` 919,296 B 和 `residual` 3,677,184 B，各有 8 个发送。rank 8–15 分别对两种张量做 TP all-gather 后重建。两颗星之间是 1 km、1 Tbps 的星间链路（ISL），TP 仍在各自的星内。
- Detailed 跟踪到的普通文本前向含 embedding、KDA／Gated MLA、Attention Residual、Dense／MoE、PP 交接、LM head 和 greedy sample。它能执行本次 decode 子批。完整混合批在 Triton fresh-prefill lowering 的 H200 TP1 限制处终止。混合批已有任务与字节证据，仍需一个可执行的 TP8 prefill 参照来验时间。该任务也只覆盖文本 eager 的已绑路径。视觉输入、DSpark、CUDA Graph、不同 fused kernel 的运行时选择和额外 metadata 传输开销需要独立验证。
- Decode 子批的模型时间 Detailed 10.3372 ms、Fast 10.8683 ms，Fast 高 5.14%。这是模型时间。服务器花费的报价墙钟时间另记。验收要求每一类可运行的 Detailed 对照都提供逐批误差，混合与长 prefill 缺证据时保持待验。

## 两轮 KV、回放及验收门槛

- 复用开关两侧的模拟端必须得到完全相同的批组成、scheduled/computed tokens、缓存命中、回传请求 ID、所选 Cell 和模拟时间。真实 KV 使用原生 vLLM 0.30.0 CPU Scheduler/Allocator，两个请求均以零提示命中送入。暖组续轮由 Scheduler 的 content prefix 采用量证明。冷对照给相同长度、独立会话，检查命中归零。KDA recurrent state 和 MLA KV 一起决定有效前缀，只保留单类的淘汰对照仍应回落。
- 本次固定两轮 fixture 来自之前的 K3 调度验证。首轮 4,096 prompt＋32 output，续轮 4,200 prompt＋5 output。复用开关两侧的暖路径均命中 3,840 token，冷对照命中 0。原生 allocator 有 3 组 KDA、1 组 MLA，分配粒度 768 token，日志报告 1,312 块。该数字来自此模型和配置下的原生布局，GLM 的 193,904 个 16-token 块属于另一几何。CPU 验证执行了调度器和分配器，实际 GPU 前向与长期容量验收需另测。
- WildChat 1× 的原始 107,861 条请求中，按绝对模拟时间对 60 秒窗口分桶。选择到达数最多的分钟 `[30060,30120)`，128 条，之后留 120 秒排空。比较逐请求 TTFT、TPOT、E2E、回传数、真实上/下行路径，记录截窗前缺失上下文、冷启动、懒建 Cell、Scheduler、批计算与通信报价各自开销。0.1 ms/batch 是主机报价目标。单列热路径、首次报价与完整 online 口径。

## 复现

使用本次指定 Linux CPU 节点 `happy-song-wanders-fin-03`。先将 `PYTHONPATH` 指向 AsterMind 验证快照 `5dd91c11b5299d6c71157301d17d437544c09b36` 的独立 checkout，将 `ORBITSERVE_MIDLAYER_ROOT` 指向其 bundled compute upstream。设置 `ORBITServe_VLLM030_PYTHON` 和 `ORBITServe_VLLM030_SOURCE` 指向装有运行依赖的 Python 和干净 vLLM v0.30.0 源码，源码 commit 为 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`。当前目录是 Final 仓库根目录。

```bash
python replay/k3_validate.py --benchmark "$REFERENCE/benchmark.py" --corpus "$REFERENCE/cases.json" \
  --case live-mixed2 --output "$RESULTS/detail-live-mixed2.json"
python replay/k3_validate.py --benchmark "$REFERENCE/benchmark.py" --corpus "$REFERENCE/cases.json" \
  --case live-mixed2 --decode-only --output "$RESULTS/detail-live-mixed2-decode.json"
python replay/k3_audit.py "$REFERENCE/benchmark.py" "$RESULTS/detail-live-mixed2.workload.json" \
  "$RESULTS/detail-live-mixed2-decode.json" "$RESULTS/task-audit.json"
python replay/k3_accept.py --benchmark "$REFERENCE/benchmark.py" --corpus "$REFERENCE/cases.json" \
  --output "$RESULTS/fast-batches.json"
python replay/k3_accept.py --upstream "$ORBITSERVE_MIDLAYER_ROOT" --live-kv replay/k3-session-fixture.json \
  --output "$RESULTS/native-kv.json"
python replay/k3_replay.py --upstream "$ORBITSERVE_MIDLAYER_ROOT" --offline "$OFFLINE" \
  --trace "$RESULTS/busy.jsonl" --offset 30060 --cutoff 60 --horizon 180 --output "$RESULTS/k3-busy"
```

第一条命令预期写出 `.workload.json` 后由 Detailed 拒绝该混合配置。离线目录对历史盘的 `physical_state.sqlite`、`state`、`graphs` 建了新路径的只读引用，产物写到服务器系统盘下的实验目录。源代码、旧盘以及源数据分别保留。日志根目录为 `/root/final-k3-20261130/results`。

## 同窗结果

| 指标 | K3 复用关闭 | K3 复用开启 | 原 Final GLM‑5.2 TP8×PP4 |
| --- | ---: | ---: | ---: |
| 网关完整回传 | 128/128 | 128/128 | 128/128 |
| Cell 运行批数 | 14,000 | 14,000 | 11,609 |
| 计算＋通信报价主机均值 | 旧探针仅记录通信 | 0.293 ms/批 | 0.446 ms/批 |
| 通信报价主机均值 | 19.672 ms/批 | 0.252 ms/批 | 见原计时惯例 |
| 名义 online 用时，含按需建 Cell | 416.45 s | 144.00 s | 18.10 s |
| 其中按需建 Cell | 118.46 s | 126.83 s | 6.75 s |
| online 扣除按需建 Cell | 297.99 s | 17.17 s | 11.35 s |
| 总主机用时 | 436.09 s | 167.11 s | 38.74 s |

四个运行（关闭、初版开启、最终开启、GLM）使用同一个 WildChat 请求文件 SHA-256。K3 三组解压后的输入、批、会话、历史绑定、上传、回传和网关结果日志均逐字节一致。最后一条回传都在相对模拟 65.4983108206361 秒，均推进到 180 秒。这一窗口实际有 2 个续轮命中，最高 1,536 token。K3 的 TTFT／TPOT／E2E P50 分别为 142.77 ms／15.82 ms／3,464.59 ms。

K3 最终报价主机时间 P50 0.048 ms、P95 0.087 ms。99% 附近的首次报价拉高了均值。独立的 15 批验证输入上，复用开关两边的 stage compute 和通信估时逐批相同。K3 扣除按需建 Cell 后的 online 比原 GLM 慢 1.51 倍，整体慢 4.31 倍，主要时间花在六个 K3 Cell 分别启动原生 Scheduler 子进程。原 GLM 一次初始化解释器后在进程内创建 Scheduler。服务器部分阶段有同机并行进程，表内是实际观测。两个模型的模拟延时按各自模型和几何输出。

本地证据在 AsterMind 工作区的 `outputs/final-k3-20261130`。GLM 对照使用归档的公式、通信复用和 vLLM overlay。为匹配归档校验值，临时恢复缺失的校准文件，并将归档文本的换行恢复为原始哈希所要求的格式。此恢复只发生在服务器实验副本。

## 启动诊断与完整批对照边界

现有 Final K3 入口在请求上传完成时同步按需创建 Cell。当前忙时运行实际使用六个 Cell，总主机 167.11 s，其中离线网络及全局初始化 23.10 s，六次按需创建 126.83 s，扣除按需创建后的在线推进 17.17 s。在线推进中，14,000 批的计算及通信报价合计 4.10 s，Scheduler RPC 规划及完成合计 7.71 s，外部网络 RPC 1.40 s，其余约 3.96 s。分解采用同一次运行的埋点。

单独的服务器探针中，三个冷 Cell 的 Scheduler 创建为 14.16–14.62 s。另一轮分层探针中，CPU 设备初始化及导入、其余 vLLM 依赖导入合计约 5.14 s，随后 ModelConfig 初始化 8.56 s，内部模型架构检查子进程 7.40 s。Hybrid KV 分配与 Scheduler 构造约 0.19 s。离线网络独立启动的 cProfile 观察到 20.09 s，主要耗在元数据 JSON 解码 13.59 s、解压 2.64 s。上述单独探针用于归因，E2E 总时间以原始同窗计时为准。

原 worker 为每个临时模型目录创建各自的 `VLLM_CACHE_ROOT`。服务器临时探针只变更该缓存目录，两个顺序启动的独立 Scheduler 从首个 14.96 s 降至第二个 7.15 s。重复启动仍有 Python 依赖导入成本。可以独立评估共享 `modelinfos` 和并行预热，同时维持每个 Cell 独立的 Scheduler、队列与 KV。现有入口继续走已验证的按需创建。

Detailed 追加两个原形状探针。原混合批的 512-token fresh prefill 行单独执行，Detailed 72.224 ms、Fast 79.112 ms，Fast 高约 9.54%。带 4,096 历史 token 的 512-token continuation 在 Detailed 复现同一个通用 TP1 错误。TP8 的 source-contract 白名单包含纯 fresh prefill 和纯 decode，当前分支仍缺 mixed 和 context prefill 的对应审查。每批整段执行和批集覆盖应分别验收。先恢复原样 513-token mixed 批和 continuation 的 TP8 参照，再逐批运行固定验证集。实际支持范围、失败样本和 Fast 相对 Detailed 误差一同交付。


## release 核对与六 Cell 同窗启动复测

最初的 Detailed 对照由 AsterMind 快照 `5dd91c11b5299d6c71157301d17d437544c09b36` 执行，测试使用 Final 的 H200 TP8×PP2 Cell 布置。另从 GitHub 独立检出 `release/v1.0.0` 当前分支头 `e6b7123101676357af668e2028a51429cf931d7d`，以 release 自带源码编译通信 allocator 和 LRU 库后原样复测。K3 TP 准入和任务降低的两个文件与初次快照逐字节相同。release 的纯 decode 和纯 fresh prefill 分别得到 10.337228839 ms 和 72.223985571 ms。原 513-token mixed 和带 4,096 历史的 512-token continuation 仍在同一个 TP8 内核准入处被拒绝。

原 126.83 s 是每个 Cell 首次收到请求时的同步创建耗时之和。历史日志显示，该轮 167.11 s 中约 147 s 与另一条 K3 长跑同机重叠。随后在相同 WildChat 窗口顺序复跑两个启动探针。六个 CPU Scheduler 仍各自独立，网络输入相同。

| 启动口径 | Cell 独立模型缓存 | 只共享 modelinfos |
| --- | ---: | ---: |
| 六个 Cell 的启动累计 | 84.34 s | 47.85 s |
| 其中首个 Cell | 14.10 s | 14.11 s |
| 后五个 Cell 单次 | 13.67–14.29 s | 6.56–6.84 s |
| 整次运行 | 116.45 s | 79.88 s |

每次本地 Cell 拓扑创建仅 1.4–2.8 ms，Fast 估时器配置约 0.8–1.2 ms。原进程模式下父进程约在启动的前 0.12–0.17 s 完成本地准备并创建子进程。子进程导入运行依赖约 5 s，之后构造 vLLM ModelConfig 约 8.25–8.72 s，其中模型架构检查再起一个进程，单次 7.14–7.57 s。原生 KV 分配和 Scheduler 构造约 0.19–0.20 s，传回 ready 后才进入第一次入队。任何 Cell 已存在时，构造入口立即返回。

共享探针只把各个临时缓存目录中的 `modelinfos` 指到同一份本次运行的临时目录。后五次都没再启动模型架构检查进程。两次复跑与原 126.83 s 的回放均回传 128 条，输入、逐批调度、会话、历史绑定、上行、回传、网关完成七份日志的解压字节相同。源码与回放入口保持原样，改动仅在服务器计时探针和本说明中。


## vLLM 0.30.0 的启动边界

核对的 vLLM 官方提交为 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`。外层按 Cell 创建的 Python Scheduler 进程由 AsterMind/Final 适配器启动。内层模型类检查进程来自原版 vLLM `ModelConfig → ModelRegistry → _run_in_subprocess`，在 `modelinfos` 缓存未命中时发生，目的是隔离导入模型类可能带来的 CUDA 初始化。vLLM 的 `Scheduler` 构造函数接收已构建的配置和 KV cache 布局。仿真适配器在这之后创建每 Cell 独立的空队列与原生 KV 管理器。

服务器的两个独立 Cell 可同一时刻启动，两个均在 14.64 s 内就绪，各有独立的 1,312 块 K3 缓存容量。这个探针验证初始化依赖独立。Final 的串行等待来自首次请求回调同步构建 Cell 的当前入口。两 Cell 并发探针没有推进 E2E 事件时间线。正式并发方案仍要在同窗比较主机时间、资源峰值和逐批及逐请求一致性。

本次诊断沿用 Final 的十 Cell 网络，WildChat 窗口实际触发六个 Cell。既有 ASPLOS ShareChat 1× 小试是四个 H200 K3 Cell。Fig. 11 目标是 128 个双星 H200 K3 Cell，ShareChat 5×，四小时。128 Cell 场景记录已有，原生新回放待验。
