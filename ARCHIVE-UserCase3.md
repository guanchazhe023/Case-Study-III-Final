# UserCase3

AsterMind / OrbitServe Case Study III 的服务器实验源码快照。采集自新版 2× 最小负载重跑使用的目录。源码保留服务器上的相对布局，`snapshot/` 对应实验机器的文件系统根目录。`source-sha256.json` 记录每个源文件的原路径和 SHA-256。

## 合入 L3 时看哪里

| 行为 | 实验源码位置 |
|---|---|
| 首 token 立即回传，剩余 token 在 decode 后统一回传 | [staged_returns.py](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/hbm100-bounded-history/staged_returns.py) |
| H200 HBM 带宽效率 100%，计算效率 70%，保持 GLM-5.2 TP8 × PP4 与 sparse prefill 分支 | [实验覆盖层](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/hbm100-bounded-history/staged_returns.py) · [Roofline 预测器](snapshot/data/orbitserve/glm-jt-e2e-PwepEZ/legacy-sparse-2x-r1/reference/mean-expert-trial/batch_roofline.py) |
| 调度完成后释放逐 token 输入历史，Cell 会话上下文按需从磁盘读取 | [bounded_history_replay.py](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/hbm100-bounded-history/bounded_history_replay.py) |
| 双出口、所有链路建链统一 2 秒 | [拓扑配置](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/input-24h.json) · [离线构建入口](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/build_physical.py) |
| 动态逐跳路由、两种 Cell 策略、两段回传 | [在线 RPC](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc/workspace/outputs/wildchat-fast-20261114/frame24_rpc.py) · [拓扑加载器](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc/loader.py) |
| 服务器实际展开执行的 Python | [legacy-busy-generated.py](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/hbm100-bounded-history/full/legacy-busy-generated.py) |

集成到 L3 时，建议接到现有的首 token 产出和请求完成回调，并将上述实验覆盖层的行为放进对应模块。两段回传分别使用发起时的网络状态。完整响应完成时间取两个到达时刻的最大值。单 token 请求只发首包。网关 TTFT 从请求发出计到首包到达，网关 TPOT 用首包到完整响应的时间差除以剩余 token 数。

## 实验入口与外部依赖

- [原始建图和 1× 启动脚本](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/run-24h.sh) 记录完整 offline 构建步骤。该文件里的初始 1× 启动段是旧参数。
- [新版 1× / 2× 串行入口](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/hbm100-staged/run-staged-queue.sh) 使用 100% HBM 和两段回传。该次 2× 最小负载在 22:11 仿真时刻因主机内存耗尽中止。
- [2× 最小负载重跑入口](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/hbm100-bounded-history/run-bounded-history-replay.sh) 先按同一忙时窗口对比原版和历史清理版，验收通过后启动全天重跑。服务器验收记录中，820 条请求的组批、KV、路径和回传时刻一致，已完成请求的输入历史由 820 份降到 0。
- 原运行依赖 Linux、Python 3.12、CPU vLLM 0.30.0 调度环境、已生成的 offline 文件和回放输入。仓库收录调度核心源码用于比对。安装环境、原始请求轨迹、离线拓扑数据库、模型权重、预测数据集和运行输出保留在实验存储中。现有脚本保留原绝对路径和数据盘校验，在新机器需要对照脚本提供对应目录或调整路径后再启动。
- 服务器实际版本见 [environment-versions.json](environment-versions.json)。在线 RPC 所需的 offline 文件及原 1× 轨迹摘要见 [RPC manifest](snapshot/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc/manifest.json)。旧 RPC 工作区中的 `tmp/offline-bounded-memory-20261114` 链接到快照里的 `/root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114`。

本仓库是供 L3 集成和复现核查的源码快照，实验文件未在生产或主仓库上合并。
