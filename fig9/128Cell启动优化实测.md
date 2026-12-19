# 128 Cell 启动优化实测

同一组 128 星、Qwen3-8B、TP2、Fast Mode 动态调度输入，2 小时仿真窗口，8 波共 2,048 个合成请求。每次实验都启动新的 Linux 进程，重新生成物理网络、拓扑和负载。两版都开启 Case 内共享 CPU 导入及通信日志压缩，关闭计算估算缓存。每个 Cell 持有独立的硬件对象、Scheduler 和 KV 状态。此次没有改动调度、组批、算子预测和链路分配算法。

## 普通计时

| 项目 | [优化前](ring128_dynamic/fresh/profile.json) | [优化后](ring128_shared_light/fresh/profile.json) |
|---|---:|---:|
| Cell 与 vLLM 启动 | 69.56 s | 26.06 s |
| 含网络、Cell 的 Simulation 构造 | 74.66 s | 32.23 s |
| 绑定与事件入队 | 9.62 s | 15.86 s |
| 回放、调度与推理 | 60.29 s | 66.30 s |
| 脚本启动至 QoS 写出 | 158.27 s | 131.04 s |
| 峰值进程树 PSS | 9.18 GiB | 9.07 GiB |

Cell 启动缩短 62.53%，端到端缩短 17.20%。Cell 启动是 Simulation 构造的一部分。每个版本各一次，计时含逐批摘要和内存采样。优化后绑定和回放等阶段用时更长，不能把全部启动节省量直接计入端到端收益。系统负载与运行波动尚未单独控制。普通计时优化后最大项为回放 50.59%，选 Cell 共 17.94 秒，已计入回放。

![优化后端到端耗时](ring128_shared_light/fresh/wall_time.png)

## 深度计时与实现

[优化前明细](ring128_deep/fresh/initialization.json)和[优化后明细](ring128_case_shared/fresh/initialization.json)均单独测量。Cell 阶段从 79.39 s 降至 31.35 s，端到端从 185.44 s 降至 138.12 s。额外打点会改变计时，和普通计时分开比较。

- 原有 128 个工作进程共执行 640 遍 Python 包全量扫描，预加载和模型检查另各一遍。现在同一 Case 首次预加载和所有 Cell 初始化完成后各完整校验一遍，合计 2 遍。保留原有模块位置、发布版本、各文件哈希和包摘要校验。启动期间，工作进程共享 Linux 文件监测队列，只轮询、从不消费事件。监测到改动或队列异常则拒绝启动。无法完整建立监测时保留各自完整检查。首轮校验在公共预加载阶段内，末轮校验在回放前完成。本机制面向本机 WSL 的本地发布目录，仅在独立的共享导入进程启用。普通 Git 工作树仍走原始校验。
- 主进程按硬件 YAML 文本复用解析后的映射，文件内容变化就重新解析。HWSpec 在每个 Cell 内深复制并重新验证。主进程准备各 Cell 的分摊时间从 20.74 s 降至 1.36 s。优化后，等待公共预加载约 14.48 s，占启动池 46.20%。[启动池分解](ring128_case_shared/fresh/startup.png)采用 6 个槽位按实际占用时间分摊。
- [文件监测](../astermind/engine/compute/upstream/src/serving/backend/case_release.py) · [WSL 发布包适配](wsl_release.py) · [硬件输入](../astermind/engine/compute/upstream/src/serving/backend/case_model_info.py) · [启动测试](../tests/unit/runtime/test_fast_startup.py)

## 结果核对与复现

四组的输入、网络标识、请求、QoS、决策、传输、计算完成、通信事件和逐 Cell 批次校验结果一致。全部 2,048 个请求完成，共 161,493 个输出 token，97,851 批，含 63,642 个双请求批。70 项单元测试通过。以下命令从仓库根目录运行，输出目录须为新目录。

```powershell
python fig9/run_wsl.py --fresh request --time-startup --share-imports --compress-trace --ring 128 --bursts 8 --dynamic-pairs --output fig9/recheck_shared
python fig9/run_wsl.py --fresh request --time-startup --deep-startup --share-imports --compress-trace --ring 128 --bursts 8 --dynamic-pairs --output fig9/recheck_shared_deep
python fig9/analyze_init.py fig9/recheck_shared_deep
python fig9/compare_startup.py fig9/ring128_dynamic fig9/ring128_deep fig9/recheck_shared fig9/recheck_shared_deep
& ./fig9/render_fresh.ps1 -Folder recheck_shared/fresh
python fig9/check_fresh.py fig9/recheck_shared/fresh
python fig9/run_wsl.py --test-fast
```
