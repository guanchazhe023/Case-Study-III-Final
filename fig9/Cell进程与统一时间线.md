# Cell 子进程、ISLSim 与统一时间线

本文记录批级接口，适用于 `timeline_granularity="batch"`。新版 Fast 的五类请求事件、独立网络队列和时间精度对照见 [请求级时间线对照](请求级时间线对照.md)。

基于 V1-Fast-w26 的 W41 提交 3254279。仿真只有一个时钟。Cell 负责估算本地执行和编排本批所需的通信。主进程统一决定共享链路上的流量何时完成，按全局事件顺序提交 token。

```mermaid
flowchart TD
    R["Engine 回放、选址、请求和会话"] -->|输入与输出传输| N
    R -->|到达 Cell| C["每 Cell 一个 vLLM 子进程"]
    C --> A["星 A 算子、访存、TP"]
    A -->|PP 发送计划| N["共享通信服务 · 全局时间线"]
    N -->|PP 完成| B["释放星 B 的后续工作"]
    B -->|批次完成，发布 token| R
    C -->|固定星间链路容量| I["同一份 ISLSim 光链路模型"]
    N -->|星间链路容量| I
    N --> F["FlowSim 统一分配带宽并记录利用率"]
```

图中的 PP 完成由 Engine 释放预先排好的后续工作。图中两段计算都在 Cell 中预测，不需要在 PP 完成时唤醒 Cell 再做一次预测。

## 双星 Cell 怎样执行一批

1. [Engine](../astermind/engine/simulation.py) 回放请求，选择 Cell，安排上行和必要的中继。请求在输入、前序和 KV 条件满足后才送进 vLLM。批中到达的请求留在队列。
2. [Cell 进程](../astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py) 维护原生 vLLM 队列和 KV。一次批次调用完成组批和[计算预测](../astermind/engine/compute/cell_compute.py)。Fast 使用原有层分组，Detail 展开 kernel、依赖和资源。主进程的 start_batch 负责把结果挂到时间线上。
3. 例如 PP2 × TP8，[Cell 通信](../astermind/engine/compute/cell_network.py) 在固定拓扑上使用主进程选择的路径。第一颗星的 8 张卡做本地计算和 TP，PP 在阶段边界向第二颗星发数据，再继续第二段计算。星内 GPU 互联用原有 Comm 模型，芯片访存计入计算预测。
4. 子进程随批次发回 PP 的发送方、接收方、负载及依赖。到达 PP 可发送的时刻，主进程执行这次延迟提交。上传、中继、PP、返回都经过[同一个通信运行时](../astermind/engine/comm/event_runtime.py)。不提前给 PP 锁带宽。实际到达事件触发后续阶段。链路占用会随新流、完成、故障和容量更新而改变。
5. 只有批次完成事件才能发布计算结果。请求生成的 token 数和用户已收到的数量分别记录。连续 decode 在可证明没有新输入时可预发下一步，结果仍等到完成时才生效。空闲子进程等消息，不按仿真时长休眠。

## 物理容量与利用率

- [ISLSim](../astermind/engine/setup/islsim.py) 是星间光链路的物理模型。固定拓扑的两端调用同一份实现，子进程按源码摘要和参数校验光链路容量。传播时延由距离决定。净容量已有 FEC 开销。地面接入段沿用 GSL 参数。
- [ISLService](../astermind/engine/comm/isl_service.py) 随通信运行时维护当前用量。每次真正发起外部传输时读取路径和容量。FlowSim 对同一时刻全部活跃流按路径约束重新分配带宽，包含端口和共享池。利用率等于各流的实际速率乘资源系数之和除以容量。满载时，新流仍然能参与公平分配。
- 各进程共享这项服务的结果。利用率只在主进程有一份，Cell 不持有会过期的流量表。运行时把动态判断留到发送时刻，因此无需为每个 PP 或 kernel 增加一次进程间往返。
- 固定双星链路示例为 `{"id":"pp","source":"termA","target":"termB","bandwidth_gbps":1000,"distance_km":1,"islsim_config":{}}`。带宽是上限。空对象选默认光学参数。可用 ORBITSERVE_ISLSIM_ROOT 指定源代码，否则依次查本机设置、同级 ISLSim 和仓库内 builder/islsim。带轨道数据时按物理输入提供链路，不能叠加固定链路模型。
- Fast 使用显式 ISLSim 固定链路、受支持的 ISLSim 物理配置，或任一 Cell 开启 `fast_link_contention` 时，所有 Cell 与请求共用分配器。历史静态独占基准不启用争用。预制的 fast_orbital_route_frames 仍沿用独立估时。

## 配置与可观测性

`SimulationConfig.compute_placement` 默认为 `auto`。可用的 colocated、DP1、设备侧 vLLM 0.30 调度器复用原进程。其他配置保留 Engine 预测。指定 `cell` 时不支持的计算部署会报错。`engine` 用于同模型对照。实际选择在 `result["measurement"]["compute_placement"]`。Fig. 9 脚本关闭整批计算估算缓存。

| 查询 | 返回内容 |
|---|---|
| `sim.cell_loads()` | 各 Cell 已选待入队、已入队未完成、排队、批中请求、KV 字节和阻塞状态 |
| `sim.request_view(id)` | 请求与会话、Cell、阶段、已生成和已送达 token |
| `sim.session_view(id)` | 按输入顺序排列的各轮请求和完成轮数 |
| `sim.link_view()` | 共享模式下当前网络帧、分配版本、各资源容量、已用和剩余 Gbps、利用率和活跃流数 |
| `summary.report()["cell_compute"]` | Fast 子进程 PID、批数、按实际发送命令统计的消息数 |

前三项面向 colocated 调度器，不向子进程轮询。启动、收尾、迁移和显式 KV 查询独立于正常批次消息。固定拓扑的 Fast 离线回放可合并相邻本地阶段，省去星内逐条事件。Detail 保留调用记录。动态拓扑、路径离开 Cell、实时控制和特殊通信策略仍可将通信规划交给主进程。跨帧回退可能在批次开始时补取分层耗时。

## 复核

从仓库根目录运行 `python fig9/run_wsl.py --detail` 或 `python fig9/run_wsl.py --optical`。前者检验 Qwen3-4B TP2 的逐 kernel 记录。后者检验双星 K3 PP2 × TP8 的 2 个短请求，显式开启 ISLSim，核对请求、调度、传输、计算完成、各外部流的进入时刻、路径和字节预算。脚本将每个请求截为 2 个输出 token，供回归测试。历史固定链路 16 Cell 对照见 [README](README.md)。
