请求模式下 `fast_mode` 通过 Detail 的 Midlayer 校准算子耗时，对邻近形状作近似预测，每批重新求解依赖图。跨星操作等待实际网络回调。旧的聚合估时已移除。下列 Fast 实验数据对应历史版本，复现原预测器请使用提交 `05550d1`。参见[当前执行流程与加速计划](doc/detail-acceleration.md)。

**[V1 Fast W41](FAST-W41.md)**

**[V1 Fast w26 · GLM-5.2 百万请求实验与运行说明](benchmark-w26/README.md)** · 107.86 万条请求，主机总耗时 3 小时 22 分 52 秒。复现原实验需另备请求轨迹和离线拓扑。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/astermind-readme-lockup-dark.png">
    <img src="assets/astermind-readme-lockup.png" alt="AsterMind" width="380">
  </picture>
</p>

<p align="center">
  <a href="doc/AsterMind-V1-Tech-Report.pdf"><strong>Technical Report</strong></a> · <a href="https://guanyu-tech.github.io/AsterMind/"><strong>Project Homepage</strong></a>
</p>

<p align="center">
  <a href="README.md" lang="en">English</a> · 简体中文
</p>

<h1 align="center">AsterMind V1: Exploring Space Intelligence</h1>

AsterMind 是一个可扩展的星座级太空智算系统仿真平台，为在轨大语言模型服务提供从单星、算力编队到完整星座的系统级评估工具。平台联合建模轨道运动、通信和计算，模拟地面请求接入、卫星转发、排队执行和结果回传的全过程。

开发者可以配置业务负载和星座场景，在星载环境约束下比较不同的建链、路由、任务调度和模型部署策略，评估端到端性能并定位影响服务表现的关键因素。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/astermind-overview-zh.png">
    <img src="assets/astermind-overview-zh.png" alt="AsterMind">
  </picture>
</p>

## 核心特性

- **覆盖不同尺度的全链路仿真。** 支持单星、算力编队和完整星座场景，评估各尺度下的设计与优化方案。
- **轨道、通信与计算联合仿真。** 在同一仿真过程中跟踪卫星位置、可见窗口、建链和路由，并模拟传输时延、带宽竞争、计算排队和模型执行。
- **可配置、可扩展的开放验证。** 支持配置星座构型、硬件资源、链路参数、模型部署和业务负载，并在建链、路由、请求调度和状态迁移等环节扩展自定义策略。

## 系统架构

![AsterMind 系统架构，展示工作负载回放、离线网络快照、调度、Cell 执行和通信](assets/astermind-architecture-zh.png)

**离线星座构建器**按时间间隔计算卫星位置和星地、星间链路条件，生成包含链路容量与传播时延的拓扑快照，供运行时查询可接入卫星和转发路径。

**状态耦合运行时引擎**按到达时间和接入网关回放请求，选择目标计算单元与转发路径，按需模拟 KV 缓存迁移。数据到齐后，请求排队组批。每批完成后，引擎更新请求进度和 KV 缓存状态，并模拟结果回传至地面网关。

## 构建与安装

### Windows（64位）

[下载 AsterMind Windows x64 安装包](https://github.com/GUANYU-Tech/AsterMind/releases/latest/download/AsterMind-Windows-x64-Setup.exe)。

### macOS（Apple 芯片）

Apple 芯片版安装包准备中，目标支持 macOS 13 或更高版本。

### Linux 源码安装

**环境依赖：** x86-64 Linux，glibc 版本至少为 2.39，并提供 Git、C/C++ 工具链和 `libnuma.so.1`。需要 Python 3.12。
```bash
git clone https://github.com/GUANYU-Tech/AsterMind.git
cd AsterMind

bash scripts/install-ubuntu-deps.sh
python3.12 -m venv .venv
source .venv/bin/activate
```

安装 Python 依赖并构建 AsterMind。构建前端需要 Node.js 和 npm。

```bash
python -m pip install -r requirements.txt
bash scripts/build.sh
```

## 快速上手

### 打开 AsterMind 前端

启动本地服务。

```bash
bash scripts/run.sh
```

打开本地仿真前端界面 [http://localhost:8766/](http://localhost:8766/)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/astermind-frontend-cn.jpg">
    <img src="assets/astermind-frontend-cn.jpg" alt="AsterMind">
  </picture>
</p>
<h1 align="center"></h1>


### 计算编队仿真

本例在 **Detail Mode** 下，采用 **TP8 × PP4** 并行配制模拟 **DeepSeek-V4-Pro** 的分布式推理过程，仿真场景中的四颗卫星各配八张 NVIDIA H200 GPU。

1. 进入「算力编队仿真」界面，点击「新建任务」。
2. 在「星座资源」选择 **NVIDIA H200**，设置 4 颗卫星、每星 8 张 GPU。静态编队选环形，间距设为 1 km。
3. 在「通信网络」中，每星使用 一组 8 卡 SU，星间链路选「默认模式」，带宽设为 400 Gbps。
4. 在「模型负载」中选择 **Deepseek-v4-pro** 和 **Detail Mode**。设置 **2 条合成请求**，将「到达分布」设为 `constant`，到达率设为 **16 请求/秒**，每条请求的输入长度设为 **20 Token**，输出长度设为 **2 Token**。
5. 在「并行部署」中选择「同池部署」，设置 **TP 8、PP 4、DP 1**，关闭 **EP**。点击「重新生成卡映射」，将四个流水线阶段分别映射到四颗卫星。
6. 在「调度运行」中将「每批请求上限」设为 **16**，关闭「分块 Prefill」，然后点击「发布任务」。在「仿真结果」中查看两条请求及其计算和通信时间线。

### 星座级仿真

**Fast Mode · 6,000 颗通信卫星 · 10 个计算编队 · 5 个地面网关 · 168 条请求**

本例模拟全球推理服务，每个编队以 TP8 × PP4 运行 GLM-5.2。总仿真时长为 360 s，前 300 s 回放请求到达轨迹，后 60 s 供已到达的请求继续执行。拓扑每 60 s 更新一次。

1. **生成物理拓扑。** 进入「完整场景仿真 → 新建任务」，在「实验配置」中选择「新建物理模型」。按下方参数设置拓扑。先移除默认地面站，再导入[网关 CSV](examples/L3_Quick_Start/gateways-quick-start.csv)，点击「追加到当前场景」。确认有 **5 个网关**，再点击「生成数据并继续」。
2. **导入请求并运行。** 在「配置实验场景」中选择刚生成的「物理拓扑数据」，确认有 **10 个 Cell**，并按下方参数设置路由。在「业务请求 → 批量导入」中导入[前 300 秒请求轨迹](examples/L3_Quick_Start/wildchat-1x-quick-start-300s.jsonl)，格式选 JSONL，应用方式选「替换当前请求」。点击「检查并预览」，确认有 **168 条请求**，再点击「应用请求」和「开始实验并查看结果」。
3. **查看结果与回放。** 在「请求性能」查看目标 Cell、完成状态及网关侧 TTFT、TPOT 和端到端时延。在「场景回放 → 播放回放」中查看请求的三维上传与回传路径。

<details>
<summary>完整复现参数</summary>

「物理模型来源」留空，移除不用的默认星座。未列出的参数保持默认。

| 界面 | 设置 |
| --- | --- |
| 物理场景 | 开始时间 `2026-11-20T00:00:00Z`，仿真时长 360 s，几何时间片间隔 60 s |
| 通信星座 | 选择「从参数生成 → Walker 参数」。轨道高度 550 km，60 个轨道面 × 每面 100 颗卫星，倾角 53°，相位 1，初始 RAAN 和初始纬度幅角均为 0°。拓扑选「Grid / 4 邻接」，硬件选「自定义硬件」，每星 6 个 ISL 终端、地面关联总上限 1。 |
| 计算星座与编队 | 创建含 10 个 Cell 的 **Fast Mode** 计算星座。按下三行配置其中一个 Cell，再点「设为模板并应用到全部 10 个 Cell」。 |
| Cell 资源与网络 | 4 颗卫星，环形，间距 1 km，高度 800 km，每星 8 张 H200 GPU，SU 分组为 8 卡 |
| Cell 模型与部署 | GLM-5.2，算力效率 70%，HBM 带宽效率 96%，「同池部署」，TP8 × PP4、关闭 EP、DP1 |
| Cell 调度与缓存 | 每批最多 32 条请求，开启「分块 Prefill」，「Prefill 分块上限」设为 `0`（按每批剩余 Token 预算决定分块大小），开启「前缀缓存」 |
| 星座轨道与接入参数 | 「晨昏太阳同步轨道」，「单星出口，指定一个成员」，成员编号 `0`，对外 ISL 终端数 2 |
| 地面站与接入 | 移除默认地面站，再用「批量导入地面站（CSV）」添加广州、新德里、约翰内斯堡、法兰克福和洛杉矶。CSV 带入经纬度、25° 最低仰角和每站 16 个终端。「地面节点用途」选「RF 网关回传」。 |
| 连接与链路预算 | 关闭 Cell 间直连，模型选「固定带宽」，按下表填写，链路有效带宽比例保持 100%。 |
| 路由与调度 | 「网络路由」选「最短累计传播距离」，「Cell 选择策略」选「最近距离」。 |

| 链路 | 每方向上限（bps） | 最大距离（km） | 建链时间（s） |
| --- | ---: | ---: | ---: |
| 通信星间 | `400000000000` | 4000 | 2 |
| 计算—通信 | `400000000000` | 4000 | 2 |
| Cell 内部 | `1000000000000` | 10 | 2 |
| 星地通用预算 | `1000000000` | 2500 | 2 |

</details>

## 贡献指南

欢迎为 AsterMind 作出贡献。提交 PR 前，请阅读 [贡献指南](CONTRIBUTING.md)，感谢所有为项目作出贡献的开发者。


## 致谢

感谢清华大学及无问芯穹研发团队的开源仿真工具[Uni3Sim](https://github.com/thu-nics/uni3sim)。AsterMind V1.0的计算仿真模块和卡间互联通信仿真模块参考了Uni3Sim的仿真方法。

## 联系方式

- **郭立栋** : [guolidong@guanyu.cn](mailto:guolidong@guanyu.cn)
- **朱振华** : [zhuzhenhua@mail.tsinghua.edu.cn](mailto:zhuzhenhua@mail.tsinghua.edu.cn)
