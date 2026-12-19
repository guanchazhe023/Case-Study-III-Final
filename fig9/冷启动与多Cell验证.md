# Fast Mode 多 Cell 冷启动与两小时仿真

本机 AsterMind WSL，V1-Fast-w26 的 3254279 加当前工作区改动。各次运行都新建工作目录、启动 Python、生成请求与物理网络、启动 Cell，结束时回收全部工作进程。沿用已安装的软件、编译库、模型配置和硬件规格，未清空操作系统页缓存。未加载上次仿真的网络、模型检查结果、KV 或预测结果。所有测量都关闭 W41 计算估算缓存。

## 冷启动对照

| 规模与输入 | 版本 | 启动仿真引擎及网络、Cell | 脚本至 QoS 写出 | 峰值 PSS |
|---|---|---:|---:|---:|
| 2 Cell，300 s，774 请求 | 原始逐进程导入 | 37.50 s | 51.57 s | 未采样 |
| 同上 | 同一 Case 内预检模型类 | 21.54 s | 35.51 s | 未采样 |
| 同上 | 预检并共享 CPU 导入 | 19.40 s | 32.04 s | 未采样 |
| 16 Cell，7,200 s，256 请求 | 原始逐进程导入 | 179.69 s | 216.56 s | 8.35 GiB |
| 同上 | 预检并共享 CPU 导入 | 25.80 s | 29.49 s | 1.79 GiB |

16 Cell 组的 Cell 启动阶段从 176.10 s 降到 22.18 s。进程树同步采样时，各 Cell 的私有内存之和取峰值后除以 16，从 475.6 MiB 降到 65.6 MiB。每个版本仅运行一次，计时包含性能探针开销。16 Cell 原始版本运行期间还短暂运行了单元测试。原始版本用相同代码切回逐进程导入和检查，避免引入不相关版本差异。

两组分别核对 37,757 和 20,996 个批次。按 Cell 汇总的 SHA-256 覆盖批次序号、请求顺序、阶段、调度和已计算 token 数、各阶段计算时间及通信时间。输入、逐请求结果、调度决策、传输、计算完成、通信事件、QoS 和网络标识均一致。128 Cell 原始启动按 16 Cell 私有内存均值粗估仅工作进程就需约 59 GiB，超出这里的 11.68 GiB WSL 内存，未做等规模原版加速比对照。

## 两小时实验设定

单轨道环，每颗星一个 Cell，Qwen3-8B，模拟两张 H200 做 TP2、PP1，原生 vLLM 0.30 CPU 调度器。使用 SGP4、ISLSim、动态地面接入、共享链路分配和请求级时间线。仿真步长 120 s，60 个快照，含终点共 61 个边界。128 星有 256 条候选链路、15,616 条物理记录。16 星的星间距更大，首轮试跑出现不可达请求，故 16 星两组统一将星间发射功率设为 40 W，128 星保持默认。不同星数间不作等网络条件比较。

输入为固定种子 981037 的合成单轮请求，输入 64 至 1,024 token，输出 32 至 128 token。负载分波到达，首波在第 10 秒，末波在第 7,090 秒。基础场景每波每个 Cell 预分配一个请求，覆盖所有工作进程。负载间有空闲期，不能线性外推到全天 WildChat 或认为是论文 Fig.9 的复现结果。

## 128 Cell 的实测

第一轮 16 波实验未压缩日志，在第 10 波前触发 1,300 MiB 可用内存保护。第 5 至第 9 波期间主进程 PSS 每波增长约 80 MiB，子进程合计相对稳定。加入无损压缩后，同一保护阈值下完整跑完 16 波。

| 场景 | 完成请求 | 批次 | Cell 启动 | 回放 | 端到端 | 峰值 PSS |
|---|---:|---:|---:|---:|---:|---:|
| [8 波，固定，未压缩](ring128/fresh/wall_time.png) | 1,024 | 82,195 | 66.99 s | 25.41 s | 125.24 s | 9.70 GiB |
| [8 波，固定，压缩](ring128_packed8/fresh/wall_time.png) | 1,024 | 82,195 | 68.73 s | 26.40 s | 123.67 s | 9.14 GiB |
| [16 波，固定，压缩](ring128_packed16/fresh/wall_time.png) | 2,048 | 161,493 | 68.38 s | 47.16 s | 145.65 s | 9.14 GiB |
| [8 波，动态，压缩](ring128_dynamic/fresh/wall_time.png) | 2,048 | 97,851 | 69.56 s | 60.29 s | 158.27 s | 9.18 GiB |

16 波固定分配中，全部 128 个进程各处理 16 个请求。P95 首 token 生成 194.71 ms，P95 TPOT 2.084 ms，P95 网关端到端 573.67 ms。Cell 启动占 46.94%，回放占 32.38%。同为 2 小时，负载增大后，固定开销的占比下降。

动态组与 16 波固定组的物理网络、2,048 条输入和输出长度序列相同。动态组每波 256 个请求，未指定目标 Cell，主进程执行 `least_loaded_per_turn`。每个 Cell 最终处理 16 个请求，共 34,209 个单请求批和 63,642 个双请求批，合计 161,493 个输出 token。调用选 Cell 函数 2,048 次共 15.54 s，占回放 25.77%，已包含在回放时间内。动态组 P95 首 token 生成 197.61 ms，P95 TPOT 2.293 ms，P95 网关端到端 587.91 ms。两组都无失败，采样均未发现交换页。到达节奏和调度方式同时变化，耗时差不能单独归因于选 Cell。

## 同一 Case 内共享了哪些内容

- 默认预检对支持的同构 Fast 配置并行执行一次原生 vLLM 模型类检查。各 Cell 使用独立临时目录，按来源、解释器和模型配置匹配。未匹配就走普通路径。
- Linux 可选参数 `Simulation(cfg, share_cpu_imports=True)` 启用本次仿真专属的单线程 CPU 预加载进程，导入依赖后通过写时复制创建工作进程。主进程维护时间线，另有一个预加载辅助进程及每 Cell 一个常驻工作进程，模型检查子进程仅在启动时存在。调度器、KV、请求状态、批次计算均在各自进程内独立执行。仅适用于支持的同构、同机部署、DP1、开启前缀缓存的原生配置，未验证所有模型的 fork 兼容性。
- `FastSummary.for_offline(sim, compress_trace=True)` 只压缩已经生成的通信日志，每 1,024 条封块，保留顺序、时间戳和内容。增加少量压缩开销。对 128 Cell 的同一 8 波输入，开关前后 82,195 批和 72,080 条通信事件等校验一致。峰值 PSS 从 9.70 GiB 降到 9.14 GiB，回放从 25.41 s 变为 26.40 s。
- 正式脚本 `scripts/run_fast_offline.py` 对应参数为 `--share-cpu-imports --compress-trace`。使用 `--no-preinspect` 可回到逐进程独立启动。未修改组批策略、算子估时、KV 管理算法或链路分配。

## 计时与内存口径

各目录的 `fresh/` 下有 `scenario.json`、`network/`、`requests.json`、`qos.json`、`profile.json`、`memory.csv`、`digests.json` 和各进程校验文件。单个工作进程内的多个初始化子步骤会和其他进程同时执行，不能把它们的耗时加到饼图里。

[进程树内存曲线](process_memory.html) 按同时采样的进程树 PSS 统计，共享页按比例分摊。16 Cell 间隔 0.4 s，128 Cell 间隔 3.2 s，采样可能漏掉短峰。饼图按墙钟时间划分，启动与网络构建重叠的部分仅计一次。计时从 Linux 仿真脚本开始，到关闭进程并写出 QoS，含逐批校验探针，排除 WSL 启动、代码打包、最终校验和绘图。TTFT 从网关请求到首 token 生成，TPOT 用首末生成时间差除以输出数减一，端到端时延含网关收到最后一段回传。

## 复现

在仓库根目录通过 PowerShell 依次执行，每次输出目录须为新目录。128 Cell 用 6 个并发启动槽位，16 Cell 用 3 个。槽位只限制同时初始化的数量。

```powershell
python fig9/run_wsl.py --fresh request --time-startup --ring 16 --bursts 16 --no-preinspect --output fig9/recheck16_before
python fig9/run_wsl.py --fresh request --time-startup --ring 16 --bursts 16 --share-imports --output fig9/recheck16_after
python fig9/compare_startup.py fig9/recheck16_before fig9/recheck16_after
python fig9/run_wsl.py --fresh request --time-startup --ring 128 --bursts 16 --share-imports --compress-trace --output fig9/recheck128
python fig9/run_wsl.py --fresh request --time-startup --ring 128 --bursts 8 --dynamic-pairs --share-imports --compress-trace --output fig9/recheck_dynamic
& ./fig9/render_fresh.ps1 -Folder recheck_dynamic/fresh
python fig9/check_fresh.py fig9/recheck_dynamic/fresh
python fig9/compare_startup.py fig9/recheck_dynamic
python fig9/render_memory.py 'recheck128=固定分配' 'recheck_dynamic=动态调度'
python fig9/run_wsl.py --test-fast
```
