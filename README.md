# Case Study III Final

这是 AsterMind / OrbitServe Case Study III 最终 2× WildChat 全天回放的源码快照。以 [UserCase3 原始归档](ARCHIVE-UserCase3.md) 为基础，补齐实际执行的 4.62 TB/s 回放、按 H200 容量设置的 KV 池、四种 Cell 策略和 Cell 内通信估时复用。

`L3-Fast` 分支还包含 Kimi K3 H200 TP8×PP2 的 Fast 回放。128 个双星 Cell、5× ShareChat 的全天最近距离入口和配置见 [K3 复跑说明](replay/K3-VALIDATION.md#128-cell-全天最近距离复跑)。

| 实验项 | 最终配置 |
|---|---|
| 部署 | 10 个 Cell，每 Cell 四星、每星 8 张 H200，GLM‑5.2 BF16，星内 TP8、星间 PP4 |
| 计算 | 分组 Roofline，70% 有效算力，4.62 TB/s 有效 HBM 带宽，长 prefill 使用 sparse MQA |
| 调度 | CPU vLLM 0.30.0，continuous batching，chunked prefill，每批最多 32 个请求、16,384 token |
| KV | 每 Cell 193,904 个 16-token 块。对每个 rank 计算 HBM 减模型权重和 16 GiB 运行时预留后的可用块数，再取最小值 |
| 网络 | 四星 1 km Ring，双出口，动态拓扑 60 秒采样，建链 2 秒。逐跳估时，关闭流级共享带宽竞争 |
| 回传 | 首 token 立即回传，剩余 token 生成结束后合并回传 |

## 最终入口

从仓库根目录运行。最后一个参数指定恢复的 vLLM 0.30.0 源码环境。

```bash
bash replay/run.sh session pilot /path/to/vllm030-recovered
bash replay/run.sh session full /path/to/vllm030-recovered
bash replay/run.sh min-load full /path/to/vllm030-recovered
bash replay/run.sh per-turn full /path/to/vllm030-recovered
bash replay/run.sh round-robin full /path/to/vllm030-recovered
```

`session` 首轮按最近可达 Cell 选址，后续固定。`min-load` 每轮重选最小负载。`per-turn` 每轮重选最近距离。`round-robin` 每请求按同一个全局游标轮询，跳过不可达的 Cell。`pilot` 回放前 245 秒到达的请求并观察至第 300 秒。`full` 的观察窗口为 86,400 秒。每个模式和阶段的输出目录由入口生成，重跑请保留旧结果并使用独立的入口副本。

## 复现所需的文件

原始脚本按实验机的路径运行，`snapshot/` 下保留对应的源码布局。在新机上先提供以下路径及外部数据。

| 路径 | 用途 |
|---|---|
| `/root/orbitserve-env/bin/python` | Linux Python 3.12 和运行依赖。版本见 [环境记录](environment-versions.json) |
| `/data/orbitserve`、`/root/astermind-roofline70-20261114` | 对应 `snapshot/` 中同名源码目录、部署配置和 vLLM 适配 |
| `/root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114` | 对应 `snapshot/` 中的 Network 读取实现 |
| `/mnt/orbitserve-2sec/dual-uplink-2sec-20261120` | 对应 `snapshot/` 中的场景配置、历史驱动和 RPC。需另外提供离线拓扑数据库、索引、位置与路由分片，参见 [RPC manifest](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc/manifest.json) |
| 上述目录下 `hbm462-2x/nearest/nearest/ten-roofline-day-jt-busy-legacy.selected_requests.jsonl.gz` | 215,722 条实际回放请求，从实验存储取得 |

RPC 工作目录的 `routing_vendor` 原为符号链接，指向 `/data/orbitserve/dual-jt-day18/workspace/outputs/wildchat-fast-20261114/routing_vendor`。按原布局恢复。vLLM 运行时由原 0.30.0 SDK 源码与 [实际调度器覆盖文件](replay/vllm030-overlay) 组成。目录中的覆盖文件需要叠到完整 SDK 上。原始请求、拓扑数据、Python 环境和逐请求日志留在实验存储。

## 运行记录

[最终执行源码和回执](replay/recorded) 包含各组服务器上生成的实际驱动及源码校验值。会话固定、逐轮最小负载、逐轮最近距离三组均推进到 24 小时，各完整回传 214,940 条。逐请求轮询对应的驱动已收录，原运行停在模拟 15:57:54。

发布前在原 Linux 实验环境中，用本仓库的入口重新跑了会话固定五分钟窗口，264 条请求全部完整回传，实际调度器为 vLLM 0.30.0，并核验了 193,904 块的 KV 池。[五分钟回执](replay/recorded/publish-smoke.json)

根目录的 `source-sha256.json` 记录旧版 UserCase3 的归档来源，最终补入文件的 SHA-256 以 `replay/recorded/source-sha256-*.json` 为准。
