# Fast 动态选址的快照查表对照

本轮在主引擎启用按 Gateway 和拓扑时间窗口构建的选址表。128 Cell 共做 262,144 次候选比较。轻量计时下，2,048 次选址累计耗时由 17.940 秒降至 0.128 秒。加上本次冷启动新增的建表工作，合计 0.375 秒，约快 47.9 倍。

## 两小时合成负载

128 星，128 个常驻 Cell，Qwen3-8B，TP2，8 波各 256 个请求，动态分配。每波内请求共享网关和到达时刻。两次均独立构建物理网络并关闭整批算力估算缓存。以下采用[原版轻量计时](ring128_shared_light/fresh/profile.json)和[优化后轻量计时](ring128_score_light/fresh/profile.json)。

| 指标 | 原版 | 快照查表 |
|---|---:|---:|
| 额外选址表构建 | 无 | 0.247 s |
| 在线选址 | 17.940 s | 0.128 s |
| 单请求在线选址 | 8.76 ms | 62.37 µs |
| 回放，包含在线选址 | 66.296 s | 43.761 s |
| 冷启动至 QoS 导出 | 131.042 s | 98.443 s |
| 进程树采样峰值 PSS | 9.07 GiB | 9.05 GiB |

建表已计入引擎初始化。在线选址占优化后总耗时的 0.13%。两次各跑一次，整轮耗时下降 24.9%，其中直接测得选址含建表节省约 17.57 秒。启动、回放其余部分和关闭进程的用时也有波动，优化后轻量运行尾段与回归测试有重叠。全天、多网关或更分散的请求可能需要更多建表工作。

![优化后的端到端耗时](ring128_score_light/fresh/wall_time.png)

## 执行路径

1. [Simulation 初始化](../astermind/engine/simulation.py#L181)在本次运行的卫星拓扑就绪后、请求回放前，按请求到达窗口和网关去重。60 个网络快照中仅 8 个窗口有请求，构建了 8 行，每行覆盖 128 个 Cell。离线阶段使用独立的拓扑读取状态，不向正式通信路径表插入未来信息。
2. [快照表](../astermind/engine/policies/selection_snapshot.py)使用与原先相同的[最少跳数搜索](../astermind/engine/policies/routing.py#L108)，从一个网关遍历一次有向图，保留可达节点、前驱边和到入口卫星的几何距离。缺少位置时沿用路由距离。故障改变图版本或重试进入未建表的窗口时，从当前网络状态构建。离线表按 50 万条树节点和候选记录限制规模，超出后按当前窗口按需构建，在线表也有容量上限。
3. [调度](../astermind/engine/policies/scheduling.py#L23)逐个请求过滤模型长度，读取未完成请求数，再按距离和 Cell ID 打破平局。保留路径表的访问和淘汰顺序，包括不可达记录。首次需要路径时从前驱树还原，已有路径仍遵循原有的保留和失效规则。正式传输继续计算路径资源、带宽竞争和到达时间。
4. 适用于 Fast 默认设备网络、min_hops 和未显式指定 Cell 的 least_loaded_per_turn、nearest_per_turn。后者只按距离和 ID 排序。其他选路、绑定策略、独立轨道路由帧和 Detail 沿用原流程。KV 分配仍由 Cell 内的 vLLM 管理。当前分数没有 KV 占用或链路利用率权重。

## 校验

[旧分段计时](ring128_selection/fresh/profile.json)和[新分段计时](ring128_score/fresh/profile.json)中，选址函数内部累计时间由 16.564 秒降至 0.120 秒。候选完整路由构造从 262,144 次降至 0，在线坐标读取从 524,288 次降至 0。新路径保留 261,120 次路径表命中和 1,024 次按树插入。分段计时探针有额外成本，与轻量计时分开报告。

四次运行的配置、请求结果、QoS、决策、传输、通信事件、计算完成摘要以及 128 个进程累计 97,851 批的校验值一致。70 项 Fast 测试和 6 项启动测试通过。[新增测试](../tests/unit/runtime/test_fast_selection_snapshots.py)覆盖动态负载、长度、断链恢复、LRU、快照切换、可达性和等价排序。扩展运行时与通信测试 104 项中 8 项失败、3 项错误，与未修改的 3254279 逐项相同。

在仓库根目录运行以下命令复核已有结果。

```powershell
python fig9/compare_startup.py fig9/ring128_shared_light fig9/ring128_selection fig9/ring128_score fig9/ring128_score_light
python fig9/check_selection.py fig9/ring128_score fig9/mode_qwen8
python fig9/check_fresh.py fig9/ring128_score_light/fresh
python fig9/run_wsl.py --test-fast
```

再次冷启动复测时，使用新的输出目录。需要分段计时时另加 `--time-selection`。

```powershell
python fig9/run_wsl.py --fresh request --time-startup --share-imports --compress-trace --ring 128 --bursts 8 --dynamic-pairs --output fig9/new_score_light
```
