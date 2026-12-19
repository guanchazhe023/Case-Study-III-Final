# Fast 模式的回放加速、内存和 128 Cell 容量

## 可回退的三个提交

| 版本 | 用途 |
|---|---|
| `b55e9fe` | 优化前框架和测量脚本 |
| `8ee50eb` | 只改变执行开销，保留原 Fast 公式。需要复现原数值时用此提交 |
| `0118ecb` | 在上一个版本之上补充向量算子计时，作为当前仿真器版本 |

代码都在原分支的 [Simulation](../astermind/engine/simulation.py) 和 [Fast 引擎](../astermind/engine/compute/fast_mode) 内。正式入口照常读取完整配置。主机需有项目原有的 vLLM 0.30 CPU 环境，命令中的输出目录应为新路径。

```bash
PYTHONPATH=. python scripts/run_fast_offline.py scenario.json results/run1 --compress-trace
```

- [调度器启动](../astermind/engine/compute/upstream/src/serving/backend/case_fork.py)在同一 Case 内为符合条件的 Linux 多 Cell 预加载 CPU 依赖。模型文件内容、调度选项、并行分区、内存预算、KV 布局和角色等一致时，可从未接收过请求的空调度器 fork。每个 Cell 仍独立持有进程、队列和 KV，写入时操作系统复制相应页面。启动输入不匹配时独立构造。Kimi-K3 的混合 KV 不套用空调度器模板。用 `--no-share-cpu-imports` 可关闭共享。
- [请求驱动器](../astermind/engine/request_driver.py)给原生 Cell 依次发出本轮全部独立授权，再按原顺序读取返回。保留每轮仿真时间边界、同一时刻的优先级以及真实 vLLM 组批。省去主进程里逐次提交到线程池的开销。
- [星内通信](../astermind/engine/compute/fast_mode/comm_reuse.py)只对固定私有路径、单星、资源独占且无逐项观察器的情况扩展原报价复用。每个绑定最多保留 128 种按副本排序的 token 和 logits 数量组合。每个新组合都走原公式和通信规划器，重新绑定时丢弃。每批重算与上下文、KV 长度有关的计算。实时星间 PP、TP、EP 和请求传输继续使用共享链路分配，未启用 W41 整批计算缓存。
- [算子估时](../astermind/engine/compute/fast_mode/predictor.py)按硬件带宽、张量维度、TP 分片、路由行数和实际 logits 行数计入 embedding、残差与归一化访存、门控激活、FA3 元数据与信号量、末层归一化、行选取、FP32 转换及贪心采样。[阶段顺序](../astermind/engine/compute/fast_mode/comm_pricing.py)在 embedding 归约前安排查表，在 logits 汇聚后安排采样。未完成的分块预填充不产生采样费用。没有用实测时间拟合系数。

## 同一真实窗口的冷启动

本机 AsterMind WSL。ShareChat 工作日 1× 第 4400 至 4640 秒，使用原始到达时间、会话和请求长度。Qwen3-8B、H200、128 个单星 TP2 Cell、一个汇聚网关、least_loaded_per_turn。每组使用新进程、新模型检查目录并重建网络，单次测量。时间包含 Python 入口至 QoS 写出，不含 Windows 侧准备归档、扫描原始数据和回收文件。峰值内存来自每 3.2 秒采样一次的进程树 PSS，可能漏掉瞬时高峰。

| 指标 | 初始框架 | 仅加速 | 加速并补充计时 |
|---|---:|---:|---:|
| 回放、调度与推理 / s | 32.49 | 14.70 | 15.95 |
| 其中选 Cell / s | 0.075 | 0.064 | 0.071 |
| Cell 初始化 / s | 18.79 | 14.36 | 10.37 |
| 端到端 / s | 72.05 | 43.53 | 40.79 |
| 峰值 PSS / GiB | 8.84 | 4.21 | 4.03 |
| 平均 TTFT / ms | 62.35 | 62.35 | 64.30 |
| 平均 TPOT / ms | 2.1343 | 2.1343 | 2.1352 |
| 平均 E2E / ms | 1900.01 | 1900.01 | 1902.71 |

主版本回放约快 2.04 倍，端到端约快 1.77 倍，峰值 PSS 下降 54.4%。不同轮的初始化和关停有波动，不能把各轮总时间差归因于单项修改。240 秒窗口内实际使用了 12 个 Cell，低负载结果不能代表满载。

三组各有 627 条输入，598 条完成，另外 29 条均超过 40,960 token 上下文限制，501,557 批、501,181 个输出 token。仅加速版本的输入、请求级结果、QoS、失败记录、网络、逐 Cell 批数和选址次数与回退点完全相同。另在 128 Cell、2,048 条合成请求的 97,851 批对照中，逐批请求与估时摘要、决策、传输、计算完成和通信事件摘要也一致。真实窗口未对每个批次单独计算摘要。

计时修正会改变事件时刻，598 条完成请求中有 12 条改变了 Cell，所有请求的 SLO 判定不变。最终回放占这次冷启动的 39.1%，选 Cell 只占回放的 0.45%。不能据此把剩余部分全部算作子进程计算。

## 与 Detail 的抽查

单 Cell、Qwen3-8B、TP2、H200。每组都比较相同的 prefill 和 decode 序列，数值为模拟的请求 E2E。Fast 使用请求级时间线、按完成回传，Detail 使用批级时间线和按批回传，另列 Fast 批级作为控制。两种回传方式在这两个短请求上的差异小于 0.001 ms。

| 输入 / 输出 token | Fast 请求级 | Fast 批级 | Detail Midlayer | 相对 Midlayer | Detail Roofline | 相对 Roofline |
|---|---:|---:|---:|---:|---:|---:|
| 128 / 4 | 12.5942 ms | 12.5942 ms | 13.7815 ms | −8.61% | 12.6032 ms | −0.07% |
| 2,048 / 8 | 47.8006 ms | 47.8004 ms | 43.6404 ms | +9.53% | 41.4546 ms | +15.31% |

第一组中 Detail 每批展开 1,026 个调用。Fast 使用按层类型分组的费用乘以出现次数，保留 36 层的投影、注意力、KV 读写、前馈以及首尾阶段。74 个模型内部通信项对应 embedding 归约 1 次、注意力归约 36 次、FFN 归约 36 次、logits 汇聚 1 次。输入分发由额外的输入传输项处理。逐类清单和原始时间见[验证数据](fast_validation.json)。

Fast 以带宽下界近似向量访存，按模型分组估算，会忽略部分指令、启动与缓存细节。Detail 是另一种预测口径。两个样本无法证明全部模型、卡型、并行度的误差上界，也不代表真实硬件实测误差。

额外用正式的 `scripts/run_fast_offline.py` 跑了 16 Cell、Llama‑3.1‑8B、A800、PP2，自动共享已启用，27 条请求全部完成，共 15,621 批。这是跨配置功能验证，没有在这组上测加速比。

## 128 Cell 的 SLO 容量

同一轨道环网、单网关、每个 Cell 32 个请求槽位、每批最多 4,096 token。所有压力档都用到了 128 个 Cell。采用原测试的生成侧 SLO，网关收到请求至生成首 token 的时间不超过 2 秒，之后每 token 的平均生成间隔不超过 200 ms。请求完成后才整段回传，客户端首 token 时延不能从这个生成侧指标直接推断。

### ShareChat 长度分布，突发 2 秒

从工作日全天满足上下文限制的 366,754 条请求中，以种子 981037 不放回抽取 8,192 组完整的输入长度、输出长度与字节数。每档取同一排列的前若干组，重设为独立会话，等间隔注入。各档平均输入约 4,840 至 4,926 token，输出约 890 至 968 token。每档间隔 120 秒，已核对上档全部回传后才开始下一档。整个实验一次冷启动。该压力测试改变了到达过程和会话关联，不等同于原始 1× 回放。

| 到达率 / 请求每秒 | 注入请求 | 峰值在途 | 达标数 | 达标率 | 达标数 / 到达窗口 | P95 TTFT | P95 TPOT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,048 | 1,733 | 2,048 | 100% | 1,024 | 0.81 s | 8.53 ms |
| 2,048 | 4,096 | 3,917 | 4,009 | 97.88% | 2,004.5 | 1.63 s | 27.20 ms |
| 3,072 | 6,144 | 6,027 | 4,533 | 73.78% | 2,266.5 | 4.00 s | 26.92 ms |
| 4,096 | 8,192 | 8,089 | 4,120 | 50.29% | 2,060 | 7.46 s | 23.18 ms |

如果要求至少 95% 请求通过，已测最高达标档为每秒 2,048 条。到每秒 3,072 条时达标率已明显下滑，按到达窗口折算的成功吞吐在这一档达到已测最大值，下一档下降 9.1%。全部 SLO 失误来自 TTFT。峰值在途从网关到达计到网关回传，含链路和排队，不能等同于同时解码的序列数。

每档从第一条到达至最后一条回传持续 79.38 至 95.16 秒。把尾部排空计入分母时，四档的达标请求数每秒分别是 25.80、48.61、55.11、43.30。两秒窗口折算值只能描述突发承载能力。持续满载上限还受会话相关性、长尾输出、网关数量和网络状态影响。此处不将突发速率当作可长期维持的 QPS。

### 固定 16,384 输入、64 输出，持续注入 6 秒

| 到达率 / 请求每秒 | 注入请求 | 峰值在途 | 达标数 | 达标率 | 达标数 / 到达窗口 | P95 TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 544 | 3,264 | 2,739 | 3,264 | 100% | 544.0 | 1.43 s |
| 640 | 3,840 | 3,306 | 2,704 | 70.42% | 450.7 | 2.54 s |
| 768 | 4,608 | 4,066 | 1,900 | 41.23% | 316.7 | 4.17 s |
| 960 | 5,760 | 5,208 | 1,473 | 25.57% | 245.5 | 6.41 s |

544 和 960 为一轮，640 和 768 为另一轮，每轮独立冷启动。此负载的达标率在每秒 544 至 640 条之间明显下降。四档的 P95 TPOT 均约为 69 ms，仍是首 token 等待超标。两组压力测试同时改变了长度和到达窗口，无法把差异单独归因于长度。不同档的卫星快照也有差异。压力测试适合比较模拟的服务质量，部分运行与其他验证重叠，未将耗时用于加速比。

## 验证和复现

Fast 测试 78 项、启动测试 6 项通过。扩展的请求及网络测试共 104 项，93 项通过，8 项失败、3 项错误。用 `b55e9fe` 重新运行，未通过的测试名称逐项一致。范围涉及路由选择、分层通信拆分、旧物理容量模型。未修改这些测试、路由策略或物理公式。测试清单和对照数据已写入[验证数据](fast_validation.json)。

本机归档启动器负责准备隔离环境、生成输入、记录墙钟时间和 PSS，仿真调用生产版 Simulation。运行以下命令时，把 `$trace` 指向 ShareChat 工作日的 `session_requests.jsonl`。每次指定新输出目录。对照命令可分别添加 `--source-revision b55e9fe` 或 `--source-revision 8ee50eb`。所有运行都关闭完整计算估算缓存。

```powershell
python fig9/run_wsl.py --fresh request --share-imports --compress-trace --ring 128 --sharechat-start 4400 --sharechat-seconds 240 --trace $trace --output fig9/new_window
python fig9/run_wsl.py --fresh request --share-imports --compress-trace --ring 128 --pulse-seconds 2 --load-rates 1024 2048 3072 4096 --trace $trace --output fig9/new_pressure
python fig9/check_pulses.py fig9/new_pressure
python fig9/run_wsl.py --fresh request --share-imports --compress-trace --ring 128 --lengths 16384 64 --pulse-seconds 6 --load-rates 544 960 --output fig9/new_long
python fig9/check_pulses.py fig9/new_long
python fig9/run_wsl.py --fresh request --share-imports --compress-trace --ring 128 --lengths 16384 64 --pulse-seconds 6 --load-rates 640 768 --output fig9/new_mid
python fig9/check_pulses.py fig9/new_mid
python fig9/run_wsl.py --probe qwen8 --lengths 128 4 --output fig9/new_short_detail
python fig9/run_wsl.py --probe qwen8 --lengths 2048 8 --output fig9/new_long_detail
python fig9/run_wsl.py --test-fast
python fig9/run_wsl.py --test
```
