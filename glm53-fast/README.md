# GLM-5.3 Fast Mode · H200 TP8 × PP2

本目录提供常规调度和 KV 迁移实验的代码、计算时延表及离线重建工具。它基于仓库根目录的 W41 引擎，使用 [engine](engine/) 下的五个源文件更新 GLM 部署、调度器接入、KV 和通信。运行前由 [prepare.py](prepare.py) 组装到新的目录。直接启动原有网页或 W41 通用入口不会自动加载此表。

## 可以独立复核的部分

在仓库根目录运行以下命令。重建表只使用 Python 标准库，不需要 GPU、模型权重或全天请求文件。

```bash
python3.12 -B glm53-fast/calibration/rebuild.py
# 第二个参数可选，输出路径必须尚不存在
python3.12 -B glm53-fast/calibration/rebuild.py /tmp/rebuilt-glm53.json
```

[重建脚本](calibration/rebuild.py) 从 [Midlayer 批次记录](calibration/samples.jsonl.gz) 生成计算表，逐字节比较 [正式运行表](runtime/gxrates.json)，再评估分开的 2,314 批。压缩文件每行依次存放样本编号、各请求的阶段/本次新增长度/历史长度、两阶段总计算时间、Indexer 时间、第一阶段计算时间、验证类别。时间单位为毫秒。验证记录不参与拟合。数据没有用户文本、会话 ID、请求轨迹或设备凭据。

| 批次类型 | 验证批数 | 平均绝对百分比误差 | P95 | 最大 |
|---|---:|---:|---:|---:|
| Prefill | 688 | 0.525% | 1.504% | 7.010% |
| Decode | 959 | 0.488% | 1.310% | 1.925% |
| Mixed | 667 | 0.413% | 1.362% | 3.541% |

参照值是相同形状的 Midlayer 计算预测。误差范围只覆盖计算时间，未衡量 H200 实机误差、排队、通信和端到端服务指标。

## 每批怎么估时

1. [采样脚本](calibration/midlayer/gxscan.py) 对指定部署的前向执行计划调用 Midlayer，计算侧去除显式跨 rank 通信及显式 MEMCPY。每个 PP 阶段将八个 TP rank 的计算服务时间取平均，两个阶段依次计时。原始采样依赖外部 ArchPrism dev 工作树，见[采样说明](calibration/midlayer/README.md)。
2. [计算预测](runtime/gxprice.py) 按本批新增 token 总量查非 Indexer 基础时间，1,733 个锚点之间线性插值。每条新增多于一个 token 的请求，按本次新增长度和历史长度对 Indexer 表做两维插值。单 token 请求各自按可见长度向上取整到 256 token 分块，合计块数后使用 775 条索引样本拟合的固定项与每块成本。索引时间按 11/21 和 10/21 分配给两个阶段。没有单独的纯 Decode 总时延表。历史分布对基础项的额外影响属于近似。
3. [运行时接入](runtime/gxbind.py) 保留 vLLM 连续组批、KV 分配与前缀缓存。[连续解码](runtime/gxturbo.py) 在满足条件时复用基础时间，随生成进度更新分块。[通信计时](engine/astermind/engine/compute/fast_mode/comm_reuse.py) 独立估算符合条件的星内 TP8 AllReduce 和 AllGather，使用 ProtoBridge H200 Ring。跨星 PP 继续走原通信路径。计算与通信相加，未模拟实时争用或计算通信重叠。
4. [仿真主循环](runtime/replay.py) 分配 4 个进程，每进程 32 个双星 Cell。每 Cell 最大并发 64，批预算 8,192，单请求长度上限 262,144，KV 块 64 token。网关路径按轨道位置采样和圆弧近似计时。常规打分权重为负载 0.9、KV 0.1。能源关闭。独立的能源受限批次不在本次复现范围内。

## 在 Linux 运行合成小样例

准备 x86-64 Linux、GCC、G++、Python 3.12、仓库运行依赖和原实验所用的 vLLM 0.30.0 源码环境。需有与 [dependencies.json](runtime/dependencies.json) 相同的 vllm 目录内容，只有版本号相同仍可能无法通过校验。以下构建会在新目录编译三个本地库，校验引擎和计时文件，再生成 4 个会话、8 条请求的合成输入。即使输入很小，也要初始化整套 128 Cell 部署。

```bash
export PYTHON="$(command -v python3.12)"
export ORBITServe_VLLM030_SOURCE=/absolute/path/to/vllm-source
export RUN_DIR="$PWD/../glm53-run"
"$PYTHON" -B glm53-fast/prepare.py "$RUN_DIR"
bash "$RUN_DIR/run.sh" run sample w5 regular aware --trial sample-input
bash "$RUN_DIR/run.sh" audit "$RUN_DIR"/score_profile/gx_results/*/trial/sample/verified.json
```

正式回放另备有权使用的全天请求和网关数据，放在 `$RUN_DIR/score_profile/h19full/{s1..s5,w1..w5}/`，格式见 [sample.py](../fig9-h200/sample.py)。s 表示 ShareChat，w 表示 WildChat。以下命令只在准备好对应输入后执行。每次使用新任务名。

```bash
bash "$RUN_DIR/run.sh" run s5_load s5 regular load
bash "$RUN_DIR/run.sh" run s5_score s5 regular aware
bash "$RUN_DIR/run.sh" run s5_move s5 kv-on aware
```

## 版本与已知问题

[原始清单](reference/release.json) 对应正式版 `62c33266c52c`。[原始计划](reference/day70.json) 共 60 次独立运行，10 个关闭迁移的实验位置复用常规打分。主机编号仅供追溯。公开打包去掉了两处未使用的本机路径和模板中本来就会丢弃的 memory_policy_file。构建时按本机编译结果生成独立版本号。不会覆盖历史任务，也不能把本地样例算入正式实验。

**已知 KV 收尾校验问题**　[当前代码](runtime/replay.py#L404) 会将抢占恢复时找回本请求 KV 的数量也计入累计命中，再和父轮可继承上限比较。ShareChat 3× 最近距离已复现误报。2×、4× 纯 KV 同一检查失败，未逐条定位。保留实验代码原行为。即使所有响应已返回，缺少 verified.json 的任务仍未通过正式验收。

## 公开包小样例记录

Linux x86-64，Python 3.12.16，构建版 `02ec09c1cc6d`，引擎 `bc204ff74271` 与正式版一致。按上述命令运行合成数据，8/8 请求回传，192 个批次，audit 通过。这个例子不验证迁移或全天性能。

回执中 fast 字段沿用 H19_FAST 的值 0。该字段不控制这次 GLM 加速。实际由 gxbind 替换计算估时，GXOPT=steady 启用连续解码路径。该例的工作进程计数为 full 8、edge 12、lite 8、steady 164。
