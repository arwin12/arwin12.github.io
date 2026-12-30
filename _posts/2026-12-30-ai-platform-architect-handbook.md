---
layout: post
title: "AI 平台架构师成长手册"
---

2026年12月29日 · @Caiculous

企业级 AI 算力平台只解决一个问题：让一批昂贵的 GPU 被很多团队安全、公平、可计费地用满。本手册带一个有 Linux 和容器基础、没做过 GPU 平台的工程师，从 GPU 和 Kubernetes 的原理走到能独立设计一套多租户算力平台。

## 目录

- [速查](#cheatsheet) · [常用公式](#formulas) · [术语表](#glossary)
- **[第一部分 地基](#part1)**：[第 1 章 AI 平台架构师做什么](#ch1) · [第 2 章 GPU 服务器](#ch2) · [第 3 章 Kubernetes：做 AI 平台必须懂的那部分](#ch3)
- **[第二部分 GPU 接入](#part2)**：[第 4 章 GPU 软件栈与 GPU Operator](#ch4) · [第 5 章 Device Plugin 与 DRA](#ch5) · [第 6 章 切分与共享：MIG、时间片、MPS](#ch6)
- **[第三部分 调度与资源池](#part3)**：[第 7 章 调度原理](#ch7) · [第 8 章 调度器选型](#ch8) · [第 9 章 资源池设计](#ch9) · [第 10 章 配额、借用与抢占](#ch10) · [第 11 章 训练作业与弹性伸缩](#ch11)
- **[第四部分 多租户](#part4)**：[第 12 章 隔离等级](#ch12) · [第 13 章 租户基线](#ch13) · [第 14 章 安全加固](#ch14)
- **[第五部分 模型服务与网关](#part5)**：[第 15 章 推理服务的平台层](#ch15) · [第 16 章 模型网关原理](#ch16) · [第 17 章 推理感知路由](#ch17) · [第 18 章 网关选型与实操](#ch18)
- **[第六部分 计量与计费](#part6)**：[第 19 章 计量](#ch19) · [第 20 章 成本与定价](#ch20) · [第 21 章 账单系统](#ch21)
- **[第七部分 运营](#part7)**：[第 22 章 可观测与 SLO](#ch22) · [第 23 章 故障与节点健康](#ch23) · [第 24 章 容量与变更管理](#ch24)
- **[第八部分 设计案例](#part8)**：[第 25 章 需求与容量计算](#ch25) · [第 26 章 架构与关键决策](#ch26) · [第 27 章 上线、验收与评审](#ch27)
- **[第九部分 实验与成长](#part9)**：[第 28 章 动手实验](#ch28) · [第 29 章 学习路线](#ch29) · [第 30 章 自测题与能力清单](#ch30)
- **[来源与核实](#sources)**

## 这份手册怎么用

**写给谁：** 会用 kubectl、写过 YAML、知道容器是什么，但没管过 GPU 集群的人。不假设你懂 CUDA 或推理引擎。

**怎么读：** 第一、二部分是地基，按顺序读。第三到第六部分对应岗位要求里的四个关键词：调度与资源池、多租户、模型网关、计费。第七部分讲上线后怎么运营，第八部分用一个完整案例把前面所有内容串起来，第九部分是实验、学习路线和自测题。每章开头写了「学完能做什么」，结尾有练习或交付物。

**和姊妹手册的分工：** 推理引擎内部（vLLM、SGLang、KV Cache、PD 分离、批处理参数）在 [LLM 推理专家成长手册](/2026/12/29/llm-inference-handbook.html) 里，本手册只讲平台怎么承载推理服务，用到时直接引过去。

### 证据怎么标

这个领域每三个月就有功能升级或废弃，二手文章很容易过期。本手册里的数字和说法按下表标注来历：

<div style="overflow-x:auto" markdown="1">

| 标注 | 意思 |
| --- | --- |
| 不标 | 来自官方文档、源码、CRD 定义或发布说明，写作时打开核对过，网页链接在正文或「来源与核实」页 |
| 实测 | 在本手册的写作环境（4 核 CPU、无 GPU）里实际跑出来的 |
| 计算值 | 用公式算的，假设写在旁边 |
| 假设 | 价格、规模这类因公司而异的输入，只用来演示算法 |
| 未实测 | 命令或配置按官方文档写成，但没在真实集群或 GPU 上跑过 |
| 待补 | 这一节没写完 |

</div>

写作环境没有 GPU，也没有可用的 Kubernetes 集群，所以所有 GPU 和集群命令都属于「未实测」。YAML 中凡是能拿到 CRD 定义的，都用对应版本的 OpenAPI schema 做过字段校验，正文会单独说明。

### 版本基线

写作日期是 2026-12-29。下表是正文所依据的版本，全部在官方仓库或发布页核对过版本号存在：

<div style="overflow-x:auto" markdown="1">

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| Kubernetes | 1.38.0 | 2026-12-16 发布，1.35 到 1.38 仍在维护期 |
| Kueue | v0.21.2 | API 只剩 `v1beta2`，`v1beta1` 已在 v0.21.0 删除 |
| NVIDIA GPU Operator | v26.7.3 | 2026-11-17 发布 |
| NVIDIA Device Plugin | v0.20.1 | 随 GPU Operator 26.7.1 发布 |
| NVIDIA DRA Driver | v0.5.x | GPU Operator 26.7.2 带的是 v0.5.1 |
| Gateway API | v1.7.0 | 标准通道 CRD |
| Gateway API Inference Extension | v1.6.2 | `InferencePool` 为 `v1` |
| LiteLLM | 1.115.1 | 2026-12-25 发布到 PyPI |
| KAI Scheduler | v0.18.0 |  |
| Volcano | v1.16.0 |  |
| HAMi | v2.11.0 |  |
| LeaderWorkerSet | v1.0.0 |  |

</div>

参数名和字段名都按这些版本写。用别的版本时，先读对应版本的 CRD 或发布说明，特别是发布说明开头的「Action Required」一节。

### 一个说明

写作时本想在本地搭一个最小计费网关做并发扣费实验，这一步被安全检查拦下了，所以第六部分的计费章节只给设计和数据模型，不附可运行的扣费代码，相应内容标为「未实测」。

## 全书地图 {#map}

下面这张图把六个主题放在一条路上：左边是一个作业或请求自上而下经过的层，右边是贯穿每一层的三件事。每个方块标了对应章节，可以按图找章。

![全书地图 · 五层加三件贯穿的事](/assets/2026-12-30/ai-platform-book-map.png)

## 速查 {#cheatsheet}

看到现象，先查什么，先动哪里。

<div style="overflow-x:auto" markdown="1">

| 现象 | 先查 | 先动 | 详解 |
| --- | --- | --- | --- |
| 分布式训练只起来一半 Pod，卡住 | 是否开了成组调度（gang） | Kueue `waitForPodsReady`，或 1.38 的 Job `spec.scheduling.schedulingPolicy.gang` | 第 7、10 章 |
| 集群 GPU 有空闲，大作业却排不上 | 空闲卡分布在几台机器上 | 装箱打分、拓扑感知、碎片整理 | 第 7 章 |
| 某团队长期占满别人的卡 | `borrowingLimit`、抢占策略 | 设借用上限，开 `reclaimWithinCohort` | 第 10 章 |
| Pod 拿到 GPU 但显存被别人吃光 | 是否用了时间片共享 | 换 MIG，或带显存隔离的方案 | 第 6 章 |
| 改了 MIG 配置后节点一直不就绪 | `nvidia.com/mig.config.state` 标签 | 先排空节点再改 | 第 6 章 |
| 升级 Kueue 后 CRD 更新被拒 | CRD 的 `status.storedVersions` | 先跑迁移脚本去掉 `v1beta1` | 第 24 章 |
| 升级 1.38 后 kube-scheduler 起不来 | 自定义配置里 `GangScheduling` 是否挂在 `permit` 下 | 删掉这一项 | 第 24 章 |
| 网关某个后端坏了，用户仍报错 | 重试次数、冷却时间、降级链 | 配 `fallbacks` 和 `cooldown_time` | 第 16、18 章 |
| 账单比日志里的 token 少 | 流式请求有没有拿到 usage | 强制 `stream_options.include_usage` | 第 19 章 |
| GPU 利用率 100% 但吞吐很低 | DCGM 的 SM 活跃度和显存带宽 | 先查 CPU 和批大小 | 第 22 章 |
| 节点反复出现 XID 错误 | XID 编号、行重映射计数 | 打污点隔离，进维修池 | 第 23 章 |
| 新租户能看到别人的服务 | 默认拒绝的 NetworkPolicy | 租户模板里加上默认拒绝 | 第 13 章 |

</div>

## 常用公式 {#formulas}

平台架构师最常算的是四笔账：一张卡一小时多少钱、一百万 token 多少钱、可用性预算有多少分钟、集群一天会坏几张卡。

每 GPU 小时成本（折旧年限 Y，整机价格 P，每机 G 张卡，功率 W 千瓦，电价 e，PUE 为机房能效系数，o 为网络、存储、人力等摊销系数）：

```text
C_gpu·h = (P ÷ (Y × 8760 × G) + (W × PUE × e) ÷ G)(1 + o)
```

每百万 token 成本（T 为单卡每秒产出 token 数，U 为平均利用率）：

```text
C_1M = (C_gpu·h × 10^6) ÷ (3600 × T × U)
```

30 天的错误预算（A 为可用性目标）：

```text
B_min = (1 − A) × 30 × 24 × 60
```

N 张卡、单卡每天故障概率为 p 时，一天内至少坏一张的概率：

```text
P = 1 − (1 − p)^N
```

第 20、22、23 章分别有这几个公式的完整算例。

## 术语表 {#glossary}

<div style="overflow-x:auto" markdown="1">

| 中文 | 英文 | 一句话 |
| --- | --- | --- |
| 成组调度 | gang scheduling | 一组 Pod 要么全部放下，要么一个都不放 |
| 装箱 | bin packing | 优先把 Pod 塞进已经用了一部分的节点，留出整机 |
| 拓扑感知调度 | topology-aware scheduling | 把一组 Pod 放进同一个机架或网络域，减少跨交换机通信 |
| 资源风味 | ResourceFlavor | Kueue 里对一类节点的抽象，例如「H100 按需机」 |
| 名义配额 | nominalQuota | 一个队列名下保证能用的量 |
| 借用 | borrowing | 队列临时用同一 cohort 里别人闲着的配额 |
| 回收 | reclaim | 配额主人回来时，把借出去的资源抢回来 |
| 动态资源分配 | DRA | Kubernetes 用 ResourceClaim 描述设备需求的新机制，替代只能数整数的扩展资源 |
| 多实例 GPU | MIG | 把一张卡在硬件上切成几个互相隔离的小卡 |
| 时间片共享 | time-slicing | 多个进程轮流用一张卡，没有显存隔离 |
| 模型网关 | model gateway / AI gateway | 所有模型请求的统一入口，负责鉴权、限流、路由、计量 |
| 端点选择器 | Endpoint Picker（EPP） | 推理网关里按 KV 缓存、队列长度挑后端 Pod 的组件 |
| 每分钟 token 数 | TPM | 网关最常用的限流单位 |
| 计量 | metering | 记下谁在什么时候用了多少 |
| 计价 | rating | 把用量乘上价格变成金额 |
| 服务等级目标 | SLO | 对外承诺的指标线，例如首字延迟 p95 小于 1 秒 |

</div>

还有几个常见简写：TP 是张量并行，PP 是流水线并行，EP 是专家并行，RDMA 是远程直接内存访问，IB 是 InfiniBand，CDI 是容器设备接口，DCGM 是 NVIDIA 的数据中心 GPU 管理工具。

# 第一部分 地基 {#part1}

## 第 1 章 AI 平台架构师做什么 {#ch1}

**学完能做什么：** 说清楚一个 AI 算力平台由哪几层组成、每层要回答什么问题，拿到需求时知道先问哪十个问题。

### 一句话定义

AI 平台架构师设计的是一个「GPU 的内部云」。业务团队提交训练作业、开发环境和推理服务，平台负责把它们放到合适的卡上，保证谁也不能抢光别人的资源，出了故障能自愈，月底能按用量给每个团队出账单。

这个岗位和推理专家的区别在于关注点：推理专家让一个模型服务在一组卡上跑得更快，平台架构师让几百个服务和作业在几千张卡上跑得又满又稳又公平。

### 五个平面

把平台拆成五层，每层有自己的核心问题和主要工具：

<div style="overflow-x:auto" markdown="1">

| 平面 | 核心问题 | 主要组件 | 本书章节 |
| --- | --- | --- | --- |
| 硬件与网络 | 买什么卡、怎么连、数据从哪来 | GPU 服务器、NVLink、RDMA 网络、并行存储 | 第 2 章 |
| 编排与设备接入 | 容器怎么看到 GPU，GPU 怎么被切分 | Kubernetes、GPU Operator、Device Plugin、DRA、MIG | 第 3 至 6 章 |
| 调度与资源池 | 谁先用、用哪批卡、不够时怎么让 | Kueue、Volcano、KAI、原生 Workload API | 第 7 至 11 章 |
| 服务与网关 | 模型怎么上线、请求怎么进来 | LeaderWorkerSet、KServe、llm-d、模型网关 | 第 15 至 18 章 |
| 经营与运营 | 用了多少、该收多少钱、坏了怎么办 | 计量、计费、监控、SLO、容量规划 | 第 19 至 24 章 |

</div>

多租户不是单独的一层，而是贯穿全部五层的约束：每一层都要回答「两个租户之间怎么隔开」，第 12 到 14 章专门讲。

### 平台的三类用户

- **训练用户：** 一次要几十到几千张卡，跑几小时到几周。最怕作业起一半卡住、跑到一半被抢、节点坏了从头再来。
- **开发用户：** 在 Notebook 里试代码，一次用一张卡或半张卡，大部分时间卡是闲着的。最怕排队。
- **推理用户：** 7×24 小时在线服务，按请求量伸缩。最怕延迟抖动和冷启动。

三类需求互相冲突：训练要整机、要长时间独占；开发要碎片化、要立刻拿到；推理要稳定、要随时扩。资源池和调度策略的设计，本质上是在这三者之间分配。

### 拿到需求先问的十个问题

1. 有多少张卡，什么型号，是一次到位还是分批到货？
2. 训练、推理、开发的大致比例是多少，高峰在什么时段？
3. 最大的单个训练作业要多少张卡？这决定是否需要跨机高速网络和拓扑感知调度。
4. 租户是公司内部团队，还是外部客户？这决定隔离做到哪一级。
5. 是否需要按用量计费？计到团队、项目还是 API Key？
6. 推理服务对外还是对内，SLO 是多少？
7. 模型从哪里来，多大，多久更新一次？
8. 现有身份系统是什么（LDAP、OIDC），审计要求是什么？
9. 机房供电和散热的上限是多少？
10. 运维团队有几个人，能不能接受自研组件？

第八部分的设计案例就是从这十个问题的答案开始推演的。

**练习：** 找你所在组织的一个真实 GPU 集群，用上面的五个平面画出它现在的样子，标出每一层用的是什么组件、哪一层是空的。

## 第 2 章 GPU 服务器 {#ch2}

**学完能做什么：** 看懂一台 8 卡 GPU 服务器的规格表，算出一个模型放不放得下、加载要多久、整机耗多少电，并知道这些数字怎么影响平台设计。

### 平台架构师需要的五个数字

一台训练和推理通用的 GPU 服务器，通常是 8 张 SXM 形态的 GPU 装在一块基板上，由 NVSwitch 两两全互联。架构师不需要懂芯片，但要记住五个数字：显存容量、显存带宽、卡间互联带宽、节点间网络带宽、整机功耗。

<div style="overflow-x:auto" markdown="1">

| 型号 | 单卡显存 | 卡间互联 | 来历 |
| --- | --- | --- | --- |
| H100 SXM | 80 GB | NVLink 4，每卡 900 GB/s | 显存来自 NVIDIA MIG 文档的 7g.80gb 规格；互联带宽是厂商公开规格，写作时未逐项打开核对 |
| H200 SXM | 141 GB | NVLink 4，每卡 900 GB/s | 显存来自 MIG 文档的 7g.141gb；互联同上 |
| B200 | 180 GB | NVLink 5，每卡 1.8 TB/s | 显存来自 MIG 文档的 7g.180gb；互联同上 |

</div>

显存决定一个模型要几张卡，带宽决定推理每秒能吐多少 token（推理为什么受显存带宽限制，见[姊妹手册](/2026/12/29/llm-inference-handbook.html)第一部分），卡间互联决定张量并行能不能跨卡，节点间网络决定训练能不能跨机扩展，功耗决定机房一排机柜能放几台。

### 模型放不放得下

模型权重的大小约等于参数量乘以每个参数的字节数。BF16 每参数 2 字节，FP8 每参数 1 字节（计算值）：

<div style="overflow-x:auto" markdown="1">

| 模型规模 | BF16 权重 | FP8 权重 | H100 80 GB 至少几张 |
| --- | --- | --- | --- |
| 8B | 16 GB | 8 GB | 1 |
| 70B | 140 GB | 70 GB | BF16 要 2 张以上，实际常用 4 张给 KV 缓存留空间 |
| 405B | 810 GB | 405 GB | BF16 超过一台 8×80 GB 的 640 GB，要跨机或量化 |

</div>

权重之外还要给 KV 缓存留显存。以 Llama 3.1 70B 为例（80 层、8 个 KV 头、头维度 128、BF16），每个 token 的 KV 缓存是 2×80×8×128×2 = 327,680 字节，一个 128K 上下文的请求就要约 43 GB（计算值）。所以平台上「一个 70B 服务占几张卡」不能只看权重，还要看业务的上下文长度和并发数。

### 卡间与节点间

- **卡间（scale-up）：** 同一台机器里 8 张卡经 NVSwitch 全互联，张量并行（TP）通常不出这台机器。GB200 NVL72 这类机架级系统把 NVLink 域扩到 72 张卡，跨机器的卡也能像同一台机器一样通信，Kubernetes 里用 NVIDIA DRA 驱动的 ComputeDomain 来分配这种域（第 5 章）。
- **节点间（scale-out）：** 训练跨机靠 RDMA 网络（InfiniBand 或 RoCE），配合 GPUDirect RDMA 让网卡直接读写显存。常见做法是每张 GPU 配一张高速网卡，同一编号的网卡接到同一台叶交换机，称为「轨道优化」（rail-optimized）组网。

平台设计上的推论：大训练作业要尽量放在同一个叶交换机或同一个机架下面，这就是第 7 章拓扑感知调度要解决的事。调度器需要知道每台机器挂在哪个交换机下，通常靠节点标签表达，例如 `cloud.provider.com/topology-block` 和 `cloud.provider.com/topology-rack`（Kueue 文档里的示例标签名，实际名字由你自己定）。

### 存储：加载时间是冷启动的大头

70B 模型 BF16 权重 140 GB，从不同带宽的存储加载所需时间（计算值，未含反序列化和显存拷贝）：

<div style="overflow-x:auto" markdown="1">

| 读取带宽 | 加载时间 |
| --- | --- |
| 1 GB/s（普通对象存储单流） | 140 秒 |
| 2 GB/s | 70 秒 |
| 10 GB/s（并行文件系统或本地 NVMe） | 14 秒 |
| 25 GB/s | 5.6 秒 |

</div>

推理服务的扩容速度受这个数字限制。第 15 章讲怎么用节点本地缓存、镜像卷和预热来压缩它。训练的瓶颈则在检查点：一次保存要把所有卡上的权重和优化器状态写出去，存储写带宽不够时，训练会在保存期间停下来。

### 电和散热

一台 8 卡 H100 服务器的标称最大功耗约 10.2 kW（厂商公开规格，未逐项核对）。64 台就是 653 kW，按机房能效系数 PUE 1.3 算，总用电约 849 kW（计算值）。很多老机房单机柜只能供 10 到 20 kW，意味着一个柜子只能放一到两台。采购前先和机房确认供电和散热，这一项卡住了，前面所有设计都要重来。

**练习：** 你们最常用的三个模型分别多大？按本章方法算出 BF16 和 FP8 下各需几张卡，再按业务最长上下文估一个请求的 KV 缓存。

## 第 3 章 Kubernetes：做 AI 平台必须懂的那部分 {#ch3}

**学完能做什么：** 解释一个申请 GPU 的 Pod 从提交到运行经过了哪些组件，读懂功能门的阶段和默认值，知道哪些 Kubernetes 能力是 AI 平台的地基。

### 一个 GPU Pod 的一生

1. 用户提交 Pod，在 `resources.limits` 里写 `nvidia.com/gpu: 1`。
2. API Server 先过准入控制，例如 ResourceQuota 检查这个命名空间的 GPU 配额够不够。
3. kube-scheduler 找到一台报告了空闲 `nvidia.com/gpu` 的节点，把 Pod 绑定上去。
4. 节点上的 kubelet 通过设备管理器调用 NVIDIA Device Plugin 的 `Allocate`，拿到要挂给容器的设备。
5. 容器运行时（containerd）借助 NVIDIA Container Toolkit 把 GPU 设备和驱动库挂进容器。

第 4 章讲第 4、5 步用到的软件，第 5 章讲用 DRA 替代第 3、4 步的新机制。

### 扩展资源的三条硬规则

`nvidia.com/gpu` 这类由设备插件上报的资源叫扩展资源。官方文档规定了几条限制，直接决定了平台怎么设计 GPU 共享：

- 只能是整数。申请 0.5 张卡是不合法的，所以「半张卡」只能靠第 6 章的切分或共享方案伪装成多个整数资源。
- 不能超卖。ResourceQuota 对扩展资源只接受 `requests.` 前缀，例如 `requests.nvidia.com/gpu: 4`，因为 requests 和 limits 必须相等。
- 调度器只认数量，不认型号和拓扑。哪张卡、和谁在同一个 NVLink 域，调度器都不知道。要区分型号，只能靠节点标签和亲和性；要感知拓扑，就要用 DRA 或第三方调度器。

### 和 AI 平台关系最大的能力

<div style="overflow-x:auto" markdown="1">

| 能力 | 在平台里的作用 | 本书章节 |
| --- | --- | --- |
| 污点和容忍 | 给 GPU 节点打污点，只让申请 GPU 的 Pod 上来，防止普通服务占位 | 第 9 章 |
| 节点标签和亲和性 | 按 GPU 型号、机架、交换机分组 | 第 7、9 章 |
| PriorityClass | 决定资源不够时谁被抢占 | 第 10 章 |
| ResourceQuota 和 LimitRange | 命名空间级别的配额和默认值 | 第 13 章 |
| Job 和 Indexed Job | 训练作业的基础，1.38 起可直接声明成组调度 | 第 7、11 章 |
| 调度框架 | 调度器的插件机制，所有高级调度都是在这里扩展 | 第 7 章 |
| 拓扑管理器 | 让 kubelet 把 GPU、网卡、CPU 分配在同一个 NUMA 节点 | 第 2 章 |

</div>

### 读懂功能门

Kubernetes 的新功能按 Alpha、Beta、GA（Stable）三个阶段推进，每个功能有一个功能门。架构师必须学会自己查这三件事：当前阶段、默认是否开启、依赖哪个 API 组。功能门的定义在官方网站源码 `content/en/docs/reference/command-line-tools-reference/feature-gates/` 下，一个功能一个文件。

几个和本书有关的例子（截至 1.38）：

<div style="overflow-x:auto" markdown="1">

| 功能门 | 1.38 的阶段 | 默认开启 |
| --- | --- | --- |
| `DynamicResourceAllocation` | GA（自 1.34） | 是 |
| `DRAPartitionableDevices` | GA（自 1.38） | 是 |
| `DRAConsumableCapacity` | GA（自 1.38） | 是 |
| `GenericWorkload` | Beta（自 1.37） | **否** |
| `TopologyAwareWorkloadScheduling` | Beta（自 1.38） | **否** |
| `HPAScaleToZero` | Beta（自 1.37） | 是 |
| `UserNamespacesSupport` | GA（自 1.36） | 是 |

</div>

注意 Beta 不等于默认开启。原生成组调度要同时满足三个条件：打开 `GenericWorkload` 功能门、打开 `WorkloadWithJob`（如果想让 Job 自动创建调度对象），并在 API Server 上用 `--runtime-config=scheduling.k8s.io/v1beta1=true` 启用默认关闭的 API 组。少一个就不生效，而且有的字段会被静默丢弃（第 7 章）。

### 规模上限和版本节奏

官方文档给出的单集群上限是 5,000 个节点、150,000 个 Pod。Kubernetes 每年发布三个小版本，每个小版本有大约一年的补丁支持。写作时 1.35 将在 2027-02-28 停止维护，所以新平台至少从 1.37 起步。

### 一个最小的 GPU Pod

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: cuda-check
spec:
  restartPolicy: Never
  nodeSelector:
    nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3   # 由 GPU Feature Discovery 打的标签，值以你节点上实际为准
  tolerations:
  - key: nvidia.com/gpu
    operator: Exists
    effect: NoSchedule
  containers:
  - name: cuda
    image: nvcr.io/nvidia/cuda:12.8.0-base-ubuntu24.04   # 标签以 NGC 上实际存在的为准
    command: ["nvidia-smi"]
    resources:
      limits:
        nvidia.com/gpu: 1
```

未实测。这个 Pod 用到了本章的三样东西：标签选型号、容忍 GPU 节点的污点、整数的扩展资源。

**练习：** 在一个测试集群里给某个节点打上 `nvidia.com/gpu=present:NoSchedule` 污点，分别提交带和不带容忍的 Pod，观察调度结果和事件信息。

# 第二部分 GPU 接入 {#part2}

## 第 4 章 GPU 软件栈与 GPU Operator {#ch4}

**学完能做什么：** 说清楚从宿主机驱动到容器里 `nvidia-smi` 中间经过了哪几层，用 GPU Operator 把这些层装起来，并知道升级驱动时会发生什么。

### 四层软件

<div style="overflow-x:auto" markdown="1">

| 层 | 做什么 | 装在哪 |
| --- | --- | --- |
| 内核驱动 | 让操作系统认识 GPU | 宿主机内核 |
| 用户态库（CUDA 驱动库、NVML 等） | 应用和驱动之间的接口 | 宿主机，运行时注入容器 |
| 容器运行时集成 | 容器启动时把设备节点和库挂进去 | NVIDIA Container Toolkit |
| Kubernetes 集成 | 把 GPU 变成可调度的资源，打标签，出指标 | Device Plugin、GFD、DCGM Exporter |

</div>

容器镜像里只装 CUDA 运行时（应用依赖的那部分），驱动留在宿主机。这就是为什么同一个镜像能在不同驱动版本的机器上跑，也是为什么驱动和 CUDA 版本有兼容矩阵。

### GPU Operator 装了什么

GPU Operator 把上面这些组件做成一组 DaemonSet，按节点标签自动部署。v26.7.1 带的组件版本（来自官方发布说明）：

<div style="overflow-x:auto" markdown="1">

| 组件 | 版本 | 作用 |
| --- | --- | --- |
| NVIDIA Container Toolkit | v1.20.1 | 容器运行时集成 |
| Device Plugin | v0.20.1 | 上报 `nvidia.com/gpu` |
| GPU Feature Discovery | v0.20.1 | 打型号、显存、MIG 能力等标签 |
| DCGM | 4.6.1-1 | GPU 监控与诊断 |
| DCGM Exporter | v4.6.1-4.8.4 | 把 DCGM 指标变成 Prometheus 格式 |
| MIG Manager | v0.15.1 | 按节点标签切 MIG |
| Driver Manager | v0.12.1 | 驱动容器的升级编排 |
| vGPU Device Manager | v0.5.1 | vGPU 场景 |

</div>

26.7.0 起还有一个新的 `GPUCluster` 资源，用来统一管理 DRA 驱动、多机 NVLink 的 ComputeDomain、DCGM 和 DCGM Exporter。它和老的 `ClusterPolicy` 不能同时用，并且要求 Kubernetes v1.34.2 以上、驱动 580 以上、运行时支持 CDI。新集群可以直接用它，老集群要先规划迁移。

### 驱动装在宿主机还是容器里

两种都行，各有代价：

- **宿主机预装驱动**（operator 里关掉 `driver.enabled`）：节点镜像自带驱动，启动快，升级要走机器镜像流程。适合有成熟镜像流水线的团队。
- **驱动容器**：operator 用一个特权 DaemonSet 加载内核模块，驱动版本由 Helm 值控制。好处是升级不用重做机器镜像，代价是节点重启顺序和内核版本耦合更紧。

不论哪种，升级驱动都要先排空节点上的 GPU 工作负载。26.7.0 起，如果驱动配置没变，补丁升级可以原地重启驱动 Pod；另外有个 `nvidia.com/gpu.deploy.client` 节点标签，可以让 operator 在驱动升级和 MIG 变更时一并重启第三方 GPU 客户端 Pod。

### 安全：容器不是强隔离边界

NVIDIA Container Toolkit 历史上出过多个容器逃逸类漏洞，多租户平台必须把它列进补丁基线：

<div style="overflow-x:auto" markdown="1">

| 编号 | 影响 | 评分 |
| --- | --- | --- |
| CVE-2025-23266（别名 NVIDIAScape） | 恶意镜像通过 OCI 钩子继承的环境变量（`LD_PRELOAD`）在宿主机上以特权执行代码；影响 Container Toolkit 1.17.7 及以前、GPU Operator 25.3.1 及以前，修复在 1.17.8 | CVSS 9.0 |
| CVE-2026-24260 | 先检查后使用的竞态条件，可能导致代码执行、提权和数据篡改；影响 Container Toolkit 1.19.0 及以前、GPU Operator 26.3.1 及以前 | CVSS 8.5 |

</div>

这两条的具体修复版本和缓解措施以 NVIDIA 产品安全公告为准。平台层面的结论写在第 12 和 14 章：容器边界对不可信租户不够，真正的多租户隔离要靠虚拟机、独立节点池或独立集群。

### 验证装好了

```bash
# 节点上应该出现 GPU 数量和型号标签
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu
kubectl get node <node> -o jsonpath='{.metadata.labels}' | tr ',' '\n' | grep nvidia

# operator 自带的验证 Pod 应该全部 Completed 或 Running
kubectl get pods -n gpu-operator
```

未实测。标签键如 `nvidia.com/gpu.product`、`nvidia.com/gpu.memory`、`nvidia.com/mig.capable` 由 GPU Feature Discovery 写入，第 9 章用它们划资源池。

**练习：** 在你们的集群上列出所有 GPU 节点的驱动版本和 GPU Operator 版本，和 NVIDIA 的兼容矩阵对一遍，记下需要升级的节点。

## 第 5 章 Device Plugin 与 DRA {#ch5}

**学完能做什么：** 说清楚两套设备接入机制的差别，知道新集群该选哪个，读懂 DRA 的四个 API 对象。

### 老办法：设备插件

设备插件是一个 DaemonSet，通过 kubelet 的 gRPC 接口注册自己，上报一个扩展资源名和一组设备 ID。调度器只看到一个整数计数。它的三个局限在第 3 章讲过：只能整数、不能超卖、不认型号和拓扑。

局限带来的实际麻烦：想给一张卡切一半，只能让插件上报假的倍数（时间片），调度器无从得知它们共享同一张物理卡；想让一个作业拿到同一个 NVLink 域里的 8 张卡，调度器也表达不了这个约束。

### 新办法：DRA

动态资源分配（DRA）把设备需求变成一等公民的 API 对象。`DynamicResourceAllocation` 功能门自 1.34 起 GA 并默认开启，API 组是 `resource.k8s.io/v1`。四个对象：

<div style="overflow-x:auto" markdown="1">

| 对象 | 谁创建 | 作用 |
| --- | --- | --- |
| `DeviceClass` | 管理员或驱动 | 定义一类设备，以及怎么用 CEL 表达式挑选设备属性 |
| `ResourceSlice` | 驱动 | 上报节点上有哪些设备、属性和容量，由驱动的控制器维护 |
| `ResourceClaim` | 用户 | 一次具体的设备申请，可被多个 Pod 共享 |
| `ResourceClaimTemplate` | 用户 | 让 Kubernetes 为每个 Pod 自动生成独立的 claim |

</div>

调度器读 ResourceSlice 来决定哪些节点满足 claim，分配结果写回 claim 的 `status.allocation`。

### DRA 在 1.38 带来了什么

三个和 GPU 平台直接相关的能力在 1.38 转为 GA：

- **可分区设备**（`DRAPartitionableDevices`）：驱动可以把一张物理卡的多种切分方式都登记出来，哪怕这些切分互相重叠，调度器保证不会同时分配两个冲突的分区。KEP 列的两个主要用例正是按需创建 MIG 分区和多机 TPU 调度。这意味着 MIG 的几何形状可以在调度时决定，不必再提前把整个节点切好（对比第 6 章的静态 MIG）。
- **可消耗容量**（`DRAConsumableCapacity`）：不同 Pod、甚至不同命名空间的多个 claim，各自占用同一台设备的一部分容量，调度器保证总和不超。驱动用 `allowMultipleAllocations` 和 `requestPolicy` 控制怎么分。这是 Kubernetes 原生表达「半张卡」的方式。
- **设备绑定条件**（`DRADeviceBindingConditions`）：外部资源准备好之前先不绑定 Pod，适合需要先配置好的网络挂载 GPU 或 FPGA。

另有 `DRAWorkloadResourceClaims`（1.37 起 Beta，默认关闭），让一个 ResourceClaim 被整个 PodGroup 共享，绕开 `status.reservedFor` 最多 256 项的限制。

### 过渡期的桥：扩展资源名

如果 `DeviceClass` 设了 `extendedResourceName`，用户仍然可以写 `resources.requests: nvidia.com/gpu: 1`，kube-scheduler 会自动生成对应的 ResourceClaim。这让存量 YAML 不用改就能跑在 DRA 上，也是 Kueue 配额统计的两条路径之一（第 10 章）。

### NVIDIA 的 DRA 驱动

仓库现在是 `kubernetes-sigs/dra-driver-nvidia-gpu`，写作时的版本是 v0.5.x，GPU Operator 26.7.2 带的是 v0.5.1。它管两类资源：

- **ComputeDomain：** 多机 NVLink（MNNVL）的抽象，保证域内 Pod 之间 NVLink 可达、域外隔离。生命周期跟随工作负载。GB200 这类机架级系统靠它。按官方说法这部分是正式支持的。
- **GPU：** GPU 分配能力（例如动态 MIG）目前尚未正式支持，Helm 安装时 GPU kubelet 插件默认关闭。

所以写作时的务实选择是：多机 NVLink 用 DRA 驱动的 ComputeDomain；普通的整卡分配继续用设备插件；MIG 用第 6 章的静态方式。等 GPU 插件正式支持后再迁移。

### 一个 DRA 申请长什么样

```yaml
apiVersion: resource.k8s.io/v1
kind: ResourceClaimTemplate
metadata:
  name: one-gpu
  namespace: team-a
spec:
  spec:
    devices:
      requests:
      - name: gpu
        exactly:
          deviceClassName: gpu.nvidia.com          # 以你集群里实际的 DeviceClass 名为准
          selectors:
          - cel:
              expression: device.attributes["gpu.nvidia.com"].productName == "NVIDIA H100 80GB HBM3"
---
apiVersion: v1
kind: Pod
metadata:
  name: trainer
  namespace: team-a
spec:
  containers:
  - name: main
    image: nvcr.io/nvidia/cuda:12.8.0-base-ubuntu24.04
    command: ["nvidia-smi"]
    resources:
      claims:
      - name: gpu
  resourceClaims:
  - name: gpu
    resourceClaimTemplateName: one-gpu
```

未实测，结构按 `resource.k8s.io/v1` 的官方示例写成；设备类名和属性键取决于你装的驱动。

**练习：** 在 1.34 以上的测试集群里 `kubectl get resourceslices -o yaml`，看驱动上报了哪些设备属性，挑两个属性写成 CEL 选择器。

## 第 6 章 切分与共享：MIG、时间片、MPS {#ch6}

**学完能做什么：** 给出「这个场景该用哪种共享方式」的判断依据，会用节点标签切 MIG，知道每种方式在隔离性上的真实边界。

### 三种方式的本质区别

<div style="overflow-x:auto" markdown="1">

| 方式 | 显存隔离 | 算力隔离 | 故障域 | 谁实现 |
| --- | --- | --- | --- | --- |
| MIG | 硬件隔离 | 硬件隔离 | 各实例独立 | GPU 硬件 + MIG Manager |
| 时间片 | 无 | 轮转，无配额 | 共享，一个崩全崩 | CUDA 驱动 |
| MPS | 控制进程按比例限制 | 按比例限制 | 共享 | CUDA MPS 控制守护进程 |

</div>

一句话判断：对外租户或生产推理用 MIG；内部开发测试用时间片；MPS 介于两者之间，但官方文档自 v0.15.0 起把设备插件里的 MPS 支持标为实验性，且不支持已开启 MIG 的设备。

### MIG：硬件切分

MIG 把一张卡切成若干个有独立显存通道和计算单元的实例。切法由硬件规定，不能任意组合。几个常见型号的档位（来自 NVIDIA MIG 用户指南的支持档位表）：

<div style="overflow-x:auto" markdown="1">

| 型号 | 档位示例 | 最多几个 |
| --- | --- | --- |
| A100 80GB / H100 80GB | 1g.10gb、2g.20gb、3g.40gb、7g.80gb | 1g 档最多 7 个 |
| H200 141GB | 1g.18gb、2g.35gb、3g.71gb、7g.141gb | 1g 档最多 7 个 |
| B200 | 1g.23gb、2g.45gb、3g.90gb、7g.180gb | 1g 档最多 7 个 |

</div>

档位名里的数字分别是计算切片数和显存大小。注意显存不是均分：A100 80GB 切 7 份，每份是 10GB 而不是 11.4GB，有一部分留给硬件。

### 两种 MIG 策略

GPU Operator 的 `mig.strategy` 有两个值：

- `single`：节点上所有 GPU 用同一个档位，资源名仍然是 `nvidia.com/gpu`，一个 MIG 实例算一个。调度器看到的是「这台机器有 56 张卡」。
- `mixed`：一个节点上存在多种档位，资源名按档位区分，例如 `nvidia.com/mig-1g.10gb`、`nvidia.com/mig-3g.40gb`，节点标签也随之变成 `nvidia.com/mig-1g.10gb.count` 这类。

平台建议：用 `single` 加上按档位划分的节点池（第 9 章），比在一个节点池里混用 `mixed` 更容易做配额和容量规划。

### 切 MIG 的操作和它的代价

```bash
# 把某个节点切成 7 个 1g.10gb
kubectl label nodes <node> nvidia.com/mig.config=all-1g.10gb --overwrite

# 看进度：pending / rebooting / success / failed
kubectl get node <node> -o jsonpath='{.metadata.labels.nvidia\\.com/mig\\.config\\.state}'

# 关掉 MIG
kubectl label nodes <node> nvidia.com/mig.config=all-disabled --overwrite
```

未实测，标签名和取值来自 GPU Operator 的 MIG 文档。

MIG Manager 收到标签变化后，会先停掉使用 GPU 的 operator 组件（设备插件、GFD、DCGM Exporter），必要时重启节点，用 mig-parted 改几何形状，再把组件拉起来。官方文档明确要求被改的 GPU 上不能有用户负载，某些环境还需要重启节点。所以这是一次有损操作：**先 cordon 再 drain，然后改标签**。把 MIG 几何形状当成节点池属性，而不是可以随时调的运行时参数。

自定义档位组合要写一个带 `config.yaml` 的 ConfigMap，在 `mig-configs` 下定义命名档位，然后用这个名字打标签。

### 时间片：便宜但没有隔离

配置写在设备插件的配置文件里：

```yaml
version: v1
sharing:
  timeSlicing:
    renameByDefault: true          # 资源名变成 nvidia.com/gpu.shared，避免和整卡混淆
    failRequestsGreaterThanOne: true  # 一个容器只能要一份，否则报 UnexpectedAdmissionError
    resources:
    - name: nvidia.com/gpu
      replicas: 10
```

8 张卡的节点会上报 80 个 `nvidia.com/gpu.shared`。官方文档反复强调：拿到一份不等于拿到十分之一的算力，只是说明这张卡被别人共享着；显存没有任何隔离，一个进程 OOM 会连累同卡的其他进程。两个参数都建议按上面这样设，`renameByDefault` 让用户在 YAML 里看得见自己拿的是共享卡，`failRequestsGreaterThanOne` 让「要两份」这种误用直接失败。

### 生态方案：HAMi

开源项目 HAMi（CNCF 孵化项目，写作时 v2.11.0）提供带显存和算力限制的 GPU 共享，用法是在 limits 里写额外的资源名：

```yaml
resources:
  limits:
    nvidia.com/gpu: 1        # 要几张物理卡
    nvidia.com/gpumem: 3000  # 每张卡分 3000M 显存
    nvidia.com/gpucores: 30  # 每张卡分 30% 算力
```

字段名来自 HAMi 仓库的示例文件，未实测。KAI Scheduler 也支持用 HAMi-core 做显存隔离（`gpuSharingMode=HamiCore`）。引入这类方案前要评估：它在驱动和内核升级时的兼容性、出问题时谁来支持、以及它和你选的调度器怎么配合。

### 怎么选

<div style="overflow-x:auto" markdown="1">

| 场景 | 建议 |
| --- | --- |
| 外部客户、合规要求 | MIG，或整卡独占 |
| 生产推理，小模型 | MIG，档位按模型显存选 |
| 内部开发、Notebook | 时间片，配合配额限制份数 |
| 批量小作业，要显存上限 | MPS 或 HAMi，接受其成熟度 |
| 大模型训练 | 整卡，不共享 |

</div>

**交付物：** 为你们的集群写一页「GPU 共享策略」，列出每个节点池用哪种方式、对应资源名是什么、用户该怎么申请。

# 第三部分 调度与资源池 {#part3}

## 第 7 章 调度原理 {#ch7}

**学完能做什么：** 解释一个分布式训练作业为什么排不上队，说清楚成组、装箱、拓扑、碎片、抢占这五件事各自解决什么问题，并用 Kubernetes 1.38 的原生 API 写出一个成组调度的 Job。

### 默认调度器为什么不够用

kube-scheduler 一次只看一个 Pod：过滤出可行节点，打分，选最高分绑定。这对无状态服务完全够用，对分布式训练有三个致命问题。

**第一，部分调度。** 一个 8 Pod 的训练作业，集群只剩 5 张卡，默认调度器会把 5 个 Pod 放下去，另外 3 个 Pending。这 5 个 Pod 占着卡等同伴，同伴永远等不来，因为卡被自己人占了。两个这样的作业互相卡死，谁也跑不完，谁也不释放。这是 AI 平台最常见的事故。

**第二，拓扑无感。** 8 个 Pod 被撒在 8 台不同机器上，跨交换机通信，训练速度可能只有同机架的几分之一。调度器不知道机器之间的网络距离。

**第三，碎片。** 每台机器剩一两张卡，加起来够一个大作业，但没有一台能放下 8 卡的 Pod。集群利用率显示 70%，大作业却永远排不上。

### 五件事

<div style="overflow-x:auto" markdown="1">

| 问题 | 机制 | 一句话 |
| --- | --- | --- |
| 部分调度 | 成组调度（gang） | 要么全放，要么一个不放 |
| 跨交换机通信 | 拓扑感知 | 把一组 Pod 放进同一个网络域 |
| 碎片 | 装箱打分 | 优先填已经用了一部分的节点，留出整机 |
| 资源不够 | 抢占 | 踢掉低优先级的，给高优先级腾地方 |
| 踢得太碎 | 组级抢占 | 要踢就整组踢，别留下半个跑不动的作业 |

</div>

### 成组调度

从 1.35 起 kube-scheduler 内置了工作负载感知调度，到 1.38 这套能力的核心部分进入 Beta。它引入三个对象，都在 `scheduling.k8s.io/v1beta1` 这个默认关闭的 API 组里:

- `Workload`：长期存在的策略模板，定义若干 `podGroupTemplates`，每个模板带一个调度策略（`basic` 或 `gang`）。一个 Workload 最多 8 个模板，创建后大部分字段不可改，只有 gang 策略里的 `minCount` 能改。
- `PodGroup`：运行时对象，从模板创建，携带策略和调度状态。Pod 通过 `spec.schedulingGroup.podGroupName` 指向它。
- `CompositePodGroup`：把若干子组再组成一个组，支持多层成组和多层拓扑约束，最多嵌套 5 层。用于「几个组一起才算一个作业」的场景，比如一个训练作业分 driver 和 worker 两组。

调度器的做法分三步：在 `PreEnqueue` 阶段压住整个组，直到 PodGroup 对象存在且已创建的 Pod 数达到 `minCount`；然后在一个调度周期里为所有未调度的 Pod 一次性找位置；如果找到的位置数达不到 `minCount`，一个都不绑定，整组进不可调度队列，把机会让给别的作业。

### 原生成组调度的开关

这是实践中最容易踩的坑，三个条件缺一不可：

1. API Server 加 `--runtime-config=scheduling.k8s.io/v1beta1=true`（这个 API 组默认关闭）。
2. 打开 `GenericWorkload` 功能门（1.37 起 Beta,但**默认关闭**）。
3. 想让 Job 自动创建这些对象,再打开 `WorkloadWithJob`（默认关闭）。

官方文档专门给了一条警告：即使功能门没开，Job API 仍然**接受** `schedulingConstraints` 和 `resourceClaims` 字段，只是 API Server 会静默丢弃它们，作业照跑，但你要的约束没生效。所以上线前一定要实际验证，而不是看 YAML 有没有被接受。

### 一个成组调度的 Job

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: distributed-training
  namespace: training
spec:
  parallelism: 8
  completions: 8
  completionMode: Indexed
  scheduling:
    schedulingPolicy:
      gang: {}                # minCount 省略时默认等于 parallelism（8）
    schedulingConstraints:
      topology:
      - key: topology.kubernetes.io/zone   # 需要 TopologyAwareWorkloadScheduling 功能门
    disruptionMode:
      all: {}                 # 整组一起被打断,而不是一个一个踢
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: trainer
        image: training-image:latest
        resources:
          limits:
            nvidia.com/gpu: 1
```

这段来自 Kubernetes 官方文档的 Job 页面。Job 控制器收到后会先建一个 `Workload`，再建 `PodGroup`，然后创建带 `schedulingGroup` 的 Pod。对象名从 Job 名和 UID 推导，带 ownerReference，Job 删除时一起回收。

`.spec.scheduling` 创建后不能加也不能删，内部字段除 `minCount` 外都不可变。改 `minCount`（或 `parallelism`）可以给 gang 作业扩缩容。

### 拓扑感知

1.38 把拓扑感知调度（TAS）推到 Beta。它的做法是把节点按拓扑键分组，生成候选「放置方案」，再给方案打分，而不是给单个节点打分。两个打分插件：

- `NodeResourcesFit`：按方案内所有节点的资源占用率打分，用 `MostAllocated` 策略，也就是倾向装得更满的方案。
- `PodGroupPodsCount`：按这个方案能放下多少个 Pod 打分。

两者默认权重都是 1。候选方案太多时，`percentageOfPlacementsToScore` 控制找到多少个可行方案就停下来打分，默认按方案节点总数自适应，从 100% 线性降到 5%。

多层拓扑要配合 `CompositePodGroup`：根组先在整个集群按粗粒度键（比如 block）切分，子组再在父组选中的节点范围内按细粒度键（比如 rack）切分。这正好对应第 2 章讲的机架和交换机结构。

### 抢占和组级抢占

普通抢占一次踢一个 Pod，对训练作业是灾难：踢掉 8 个 Pod 里的 1 个，剩下 7 个继续占着卡但算不出东西。工作负载感知抢占让调度器按 PodGroup 整体考虑，`disruptionMode` 有两个值：`single` 是逐个打断，`all` 是整组一起。注意 1.38 把原来的 `PodGroupPreemptionPolicy` 功能门并进了 `GenericWorkload`。

### 升级 1.38 的一个坑

从 1.38 起，`GangScheduling` 插件不再实现 `Permit` 扩展点,只走 `PreEnqueue` 和 `PlacementFeasible`。如果你的自定义 `KubeSchedulerConfiguration` 里把 `GangScheduling` 列在 `plugins.permit.enabled` 下,**升级后 kube-scheduler 起不来**。升级前先删掉这一项。

### 原生能力和第三方调度器的分界

原生 Workload API 解决了成组、拓扑、组级抢占。它没解决的是配额：谁能用多少、借用、回收、公平分享。那是第 8 到 10 章的 Kueue 和其他队列系统要做的事。

**练习：** 在测试集群上打开三个开关，提交上面那个 Job，然后把集群可用 GPU 减到 7 张，观察 PodGroup 的 `PodGroupInitiallyScheduled` 条件和 Pod 的 `PodScheduled` 条件分别说了什么。

## 第 8 章 调度器选型 {#ch8}

**学完能做什么：** 在原生能力、Kueue、Volcano、KAI 之间做出选择，并说清楚选择的依据和代价。

### 四个选项

<div style="overflow-x:auto" markdown="1">

| 方案 | 定位 | 成组 | 配额与借用 | 拓扑感知 | GPU 共享 |
| --- | --- | --- | --- | --- | --- |
| 原生 Workload API | 调度器内置，1.38 核心能力 Beta | 有 | 无 | 有 | 无 |
| Kueue | 作业排队和配额，不替换调度器 | 有 | 强 | 有 | 靠底层 |
| Volcano | 完整的批调度器，CNCF 孵化 | 有 | 有 | 有 | 配合 HAMi |
| KAI Scheduler | GPU 优先的调度器，层级队列 | 有 | 有 | 有 | 内置多种模式 |

</div>

### Kueue：排队的那一层

Kueue 不替换 kube-scheduler。它在作业进入集群之前拦一道：作业先变成一个 `Workload` 对象排在队里，Kueue 判断配额够不够，够了才「准入」，把 Job 的 `suspend` 置为 false，交给 kube-scheduler 去放 Pod。

这个分工的好处是和现有集群正交：不改调度器、不改 Pod、不影响在线服务。代价是 Kueue 只管到配额和准入，Pod 具体落在哪台机器仍由 kube-scheduler 决定（除非启用它的深度集成特性）。

Kueue 的核心对象：

- `ResourceFlavor`：一类节点的抽象，用 `nodeLabels` 匹配，可以挂拓扑。
- `ClusterQueue`：集群级配额池，按 flavor 和资源定额度。
- `LocalQueue`：命名空间里的入口，指向一个 ClusterQueue。用户只写 LocalQueue 的名字。
- `Cohort`：若干 ClusterQueue 组成的借用圈，支持树状层级。
- `Workload`：每个作业对应一个，记录排队和准入状态。

写作时版本 v0.21.2，API 只剩 `v1beta2`。

### Volcano

CNCF 孵化项目，写作时 v1.16.0，基于 kube-batch。它是一个完整的调度器，和 kube-scheduler 并行运行，作业指定 `schedulerName: volcano` 来使用。生态集成广：Spark、Flink、Ray、PyTorch、MPI、Kubeflow 都有对接。如果你的平台同时跑大数据和 AI，Volcano 的覆盖面是优势。

### KAI Scheduler

写作时 v0.18.0，同样基于 kube-batch，定位是 GPU 集群。特点是层级队列（`scheduling.run.ai/v2` 的 `Queue` 对象，只有叶子队列能提交作业）、配额加超配权重、内置多种 GPU 共享模式。队列的资源单位值得注意：CPU 是毫核、内存是 MB、GPU 是个数，配额 `-1` 表示无限，`0` 或不设表示没有保证资源。

它的 GPU 共享模式有四种：`Disabled`、`NonMemoryEnforced`（默认，不强制显存隔离）、`HamiCore`（用 HAMi-core 做显存隔离）、`NvFractions`。

### 怎么选

按这个顺序问：

1. **只需要成组和拓扑，不需要配额吗？** 用原生 Workload API，少一个组件。前提是集群在 1.37 以上，并且能接受 Beta 功能。
2. **需要多团队配额、借用、回收吗？** 用 Kueue。它是 Kubernetes SIG 的项目，和原生 API 共同演进，v0.21 已经能对接原生的 Workload 对象。
3. **同时跑大数据和 AI，需要广泛的框架集成吗？** 用 Volcano。
4. **GPU 是绝对主角，需要细粒度共享和层级队列吗？** 评估 KAI。

两个常见的组合反而要小心：Kueue 加第三方调度器同时启用成组，可能重复实现同一件事并互相干扰；多个调度器共存时，同一个节点的资源账可能被两个调度器各自计算一遍。

### 版本纪律

这类组件迭代很快，升级前必须读发布说明开头的「Action Required」。举两个真实例子：

- Kueue v0.21.0 删除了 CRD 里的 `v1beta1`。升级前如果没跑过迁移脚本、没从 CRD 的 `status.storedVersions` 里去掉 `v1beta1`，**CRD 更新会被拒绝**，升级卡住。
- 同一版本里 `ManagedJobsNamespaceSelectorAlwaysRespected` 功能门被移除，配置里还留着它，Kueue 直接起不来。

把「读 Action Required」写进你们的升级检查单,第 24 章有完整模板。

**练习：** 给你们平台的调度需求列一张表：成组、配额、借用、抢占、拓扑、GPU 共享各要不要，然后对照本章四个方案，写出选型结论和它的代价。

## 第 9 章 资源池设计 {#ch9}

**学完能做什么：** 把一堆 GPU 机器划成若干资源池，说清楚每个池的边界依据，并用节点标签、污点和 ResourceFlavor 表达出来。

### 资源池是什么

资源池是一组「对调度器来说可以互换」的机器。同一个池里的任意一台机器都能满足同类请求，不同池之间不能互换。划池的本质是：把那些「不能互换」的差异显式表达出来。

### 五条划分依据

<div style="overflow-x:auto" markdown="1">

| 依据 | 为什么不能混 | 怎么表达 |
| --- | --- | --- |
| GPU 型号 | H100 和 A100 性能差一倍，混在一起用户无法预期 | 节点标签 `nvidia.com/gpu.product` |
| 切分方式 | 整卡和 MIG 实例的资源名不同 | 标签 + 不同的资源名 |
| 网络能力 | 有无 RDMA 决定能不能跑多机训练 | 节点标签,例如 `net=rdma` |
| 计费模式 | 按需和竞价的可靠性不同 | 标签 + ResourceFlavor |
| 归属 | 某个团队出钱买的专用机器 | 标签 + 污点 |

</div>

一个实用原则：**池的数量要少**。每多一个池，碎片就多一分，容量规划就复杂一分。能用配额解决的问题，不要用划池解决。专用机器优先用「配额保证 + 借用上限」表达，而不是物理隔离出一个池，这样闲时还能被别人用。

### 三层表达

```yaml
# 第一层:节点打标签（GPU Feature Discovery 会自动打一部分）
# kubectl label node gpu-01 pool=h100-ondemand net=rdma

# 第二层:污点,挡住不相干的负载
# kubectl taint node gpu-01 nvidia.com/gpu=present:NoSchedule

# 第三层:ResourceFlavor,把标签变成调度器认识的「风味」
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata:
  name: h100-ondemand
spec:
  nodeLabels:
    pool: h100-ondemand
  nodeTaints:
  - key: nvidia.com/gpu
    value: present
    effect: NoSchedule
  topologyName: rack-topology        # 挂上拓扑,见第 7 章
```

未实测，字段按 Kueue v0.21.2 的 CRD 写成。`nodeTaints` 让 Kueue 在准入时自动给 Pod 加上对应的容忍。

### 拓扑对象

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: Topology
metadata:
  name: rack-topology
spec:
  levels:
  - nodeLabel: cloud.provider.com/topology-block
  - nodeLabel: cloud.provider.com/topology-rack
  - nodeLabel: kubernetes.io/hostname
```

层级从粗到细。节点必须带齐这些标签，Kueue 才能用它做拓扑感知。标签值不要求全局唯一：两个 block 下可以各有一个叫 rack-1 的机架。

### 给池留多少余量

三类余量，都要算进容量：

- **维修余量：** 坏卡、换件、驱动升级期间不可用的机器。第 23 章会算，一个 512 卡的集群一周大约有 2 张卡出问题。按 5% 起步。
- **碎片余量：** 装箱不可能 100% 完美。大作业越多，碎片越大。按 5% 到 10%。
- **突发余量：** 推理流量高峰、训练作业重启。按业务峰谷比定。

一个池如果长期跑在 95% 以上，大作业就会开始排不上队，用户体验急剧变差。把目标利用率定在 70% 到 85% 之间，高于这个区间就该扩容了，第 24 章讲怎么定这条线。

### 混部的边界

常见问题：推理服务和训练作业能不能放一台机器？技术上可以，实践上要看两件事。一是显存：训练作业显存用量波动大，可能把推理服务挤 OOM。二是抢占：推理服务不能被抢占，训练可以，混在一起时抢占逻辑会变复杂。

稳妥的做法是分池，然后用 Kueue 的 cohort 让训练在推理闲时借用推理池的配额（第 10 章）。这样物理上隔离，逻辑上仍然共享。

**交付物：** 画一张你们集群的资源池图，每个池标注：机器数、GPU 型号和数量、节点标签、污点、归属、目标利用率。

## 第 10 章 配额、借用与抢占 {#ch10}

**学完能做什么：** 写出一套完整的 Kueue 配置，让三个团队既有保底配额，又能在别人闲时借用，并说清楚借用的资源什么时候会被收回。

### 为什么不用 ResourceQuota

Kubernetes 原生的 ResourceQuota 是硬墙：超过配额的 Pod 直接创建失败。对 AI 平台有两个问题：一是别人闲着的卡借不到，整体利用率上不去；二是作业创建失败而不是排队，用户要自己写重试。

Kueue 的模型是：超过配额的作业排队等待，配额空出来自动准入；同一个 cohort 里的团队可以互相借用闲置配额；配额主人回来时，借出去的资源会被回收。

### 三个概念

- **nominalQuota（名义配额）：** 这个队列保证能用的量。
- **borrowingLimit（借用上限）：** 最多能从 cohort 借多少。不设表示可以借走 cohort 里所有闲置的量。
- **lendingLimit（借出上限）：** 自己闲着时最多让别人借走多少。不设表示全部可借。

设 `lendingLimit` 的典型场景：团队 A 的作业启动很慢，不希望自己的卡被借光导致要等别人释放。留一部分不外借，自己随时能用。

### 一套完整配置

三个团队共享 64 张 H100，保底分别是 32、16、16 张。

```yaml
# 1. 借用圈
apiVersion: kueue.x-k8s.io/v1beta2
kind: Cohort
metadata:
  name: gpu-pool
---
# 2. 训练团队:保底 32 卡,最多借 16 卡,自己闲时最多借出 24 卡
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: team-training
spec:
  cohortName: gpu-pool
  namespaceSelector:
    matchLabels:
      team: training
  queueingStrategy: BestEffortFIFO
  resourceGroups:
  - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
    flavors:
    - name: h100-ondemand
      resources:
      - name: "nvidia.com/gpu"
        nominalQuota: 32
        borrowingLimit: 16
        lendingLimit: 24
      - name: "cpu"
        nominalQuota: 384
      - name: "memory"
        nominalQuota: 3Ti
  preemption:
    reclaimWithinCohort: Any          # 借出去的配额可以抢回来
    withinClusterQueue: LowerPriority # 队内按优先级抢占
---
# 3. 推理团队:保底 16 卡,不外借（在线服务要随时能扩）
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: team-inference
spec:
  cohortName: gpu-pool
  namespaceSelector:
    matchLabels:
      team: inference
  resourceGroups:
  - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
    flavors:
    - name: h100-ondemand
      resources:
      - name: "nvidia.com/gpu"
        nominalQuota: 16
        lendingLimit: 0               # 一张都不借出去
      - name: "cpu"
        nominalQuota: 192
      - name: "memory"
        nominalQuota: 1536Gi
  preemption:
    reclaimWithinCohort: Any
    withinClusterQueue: Never         # 在线服务之间不互相抢
---
# 4. 用户入口
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: default
  namespace: training-prod
spec:
  clusterQueue: team-training
```

未实测，字段按 Kueue v0.21.2 的 CRD（`clusterqueues.kueue.x-k8s.io`，存储版本 `v1beta2`）写成。注意 `cohortName` 这个字段名：老版本文档里是 `cohort`。

用户提交作业时只加一个标签:

```yaml
metadata:
  labels:
    kueue.x-k8s.io/queue-name: default
```

### 借用的三条规则

官方文档把准入语义写得很精确，实践中最容易误解的是这三条：

1. 一个 ClusterQueue 只能借用**它自己定义过的** flavor。想借某个 flavor，哪怕额度是 0，也必须在自己的 `resourceGroups` 里写出来。
2. 对一个资源,一次只能从**一个** flavor 借。
3. Kueue 优先调度那些不需要借用就能放下的作业。多个作业都需要借用时，默认按优先级排，关掉 `PrioritySortingWithinCohort` 则按创建时间。

### 抢占策略

`reclaimWithinCohort` 管的是「借出去的配额怎么收回」：

- `Never`（默认）：不收回。别人借走了就等他跑完。
- `LowerPriority`：只抢优先级更低的作业。
- `Any`：只要对方在超额使用，不论优先级都能抢。

`withinClusterQueue` 管的是队列内部：`Never`、`LowerPriority`、`LowerOrNewerEqualPriority`（同优先级时抢更新的那个）。

一个实践建议：**推理队列设** **`withinClusterQueue: Never`**。在线服务之间互相抢占会造成级联故障。训练队列可以开，让高优先级的紧急实验插队。

### 公平分享

配额之外还有一层：如果 cohort 里有大量闲置资源，谁先抢到就是谁的，会出现一个团队长期占满的情况。打开公平分享后，Kueue 按「主导资源份额」排序，份额低的团队优先，并且可以抢占份额高的团队。权重写在 Cohort 或 ClusterQueue 的 `fairSharing.weight` 上。

官方文档里有一个证明：公平分享的抢占策略不会导致两个作业互相抢占的死循环。结论是安全的，但层级 cohort 的情况下这个证明还不完整，文档自己注明了这一点。

### 全组就绪

配额解决了「够不够」，没解决第 7 章那个死锁：两个作业各拿一半资源互相等。Kueue 的 `waitForPodsReady` 是它的解法：

```yaml
waitForPodsReady:
  timeout: 30m          # 超时没全就绪就驱逐重排
  recoveryTimeout: 5m   # 已运行的作业有 Pod 掉了,给多久恢复
  blockAdmission: true  # 一次只准入一个作业,彻底避免死锁
  requeuingStrategy:
    timestamp: Eviction
    backoffLimitCount: 5
    backoffBaseSeconds: 60
```

自 v0.19 起这个功能默认启用，即使配置里没写这一段。`blockAdmission: true` 是最保险的设置，代价是作业只能一个一个准入，大规模集群下准入吞吐会降低。

### DRA 作业的配额

用 DRA 申请设备的作业，Kueue 有两条统计路径：一是作业写 `ResourceClaimTemplate`，Kueue 按配置里的 `deviceClassMappings` 把 DeviceClass 映射成一个逻辑资源名来计费；二是作业仍然写 `resources.requests: nvidia.com/gpu: 1`，由 kube-scheduler 自动生成 claim，Kueue 识别出来避免重复计算。

第二条路更省事，Kueue v0.19 起默认启用，但要求 Kubernetes 那边的 `DRAExtendedResource` 功能门也开着。Kueue 的 DRA 支持要求集群在 1.34 以上。

### 验证配置对不对

```bash
# 队列是否 Active,配额用了多少
kubectl get clusterqueue -o wide
kubectl describe clusterqueue team-training

# 作业排在第几位,为什么没准入
kubectl get workloads -n training-prod
kubectl describe workload <name> -n training-prod
```

未实测。`describe workload` 的 conditions 会直接说明原因：配额不够、等待 admission check、还是等全组就绪。这是排查「作业为什么不跑」的第一现场。

**交付物：** 为你们的团队写出完整的 ClusterQueue 配置，并回答三个问题：某团队最多能占多少卡？它的卡最多被借走多少？别人借走后多久能收回？

## 第 11 章 训练作业与弹性伸缩 {#ch11}

**学完能做什么：** 为训练作业选对工作负载类型，设计一套容错和检查点策略，并说清楚自动扩缩容在 GPU 场景的真实边界。

### 用哪种工作负载对象

<div style="overflow-x:auto" markdown="1">

| 对象 | 适合 | 说明 |
| --- | --- | --- |
| Job（Indexed） | 单机多卡，或自己管通信的多机作业 | 1.38 起可直接声明成组和拓扑 |
| Kubeflow Trainer | PyTorch、TensorFlow 等框架训练 | 写作时 v2.4.0，`TrainJob` 对象 |
| LeaderWorkerSet | 一主多从的推理或训练 | 写作时 v1.0.0，API 为 `v1` |
| JobSet | 多个异构 Job 组成一个作业 | 适合 driver + worker 结构 |

</div>

选择原则：能用 Job 就用 Job，少一个组件少一层故障。需要框架特定的环境变量注入（比如 PyTorch 的 `MASTER_ADDR`、`RANK`）时，再上 Trainer 或 JobSet。

### 容错:三个层次

训练作业跑得越久，中断概率越高。第 23 章会算：一个 1024 卡的作业，按单卡五年平均无故障时间估算，平均约 43 小时就会遇到一次硬件故障（计算值）。所以容错不是可选项。

**第一层，进程级重试。** Job 的 `backoffLimit` 和 Pod 的 `restartPolicy`。只能处理偶发的软件崩溃。

**第二层，检查点。** 定期把模型权重和优化器状态写出去，崩溃后从最近的检查点恢复。检查点间隔是个权衡：写得太勤，存储带宽成为瓶颈，训练变慢；写得太稀，崩溃后重算的时间长。一个常用的经验是让检查点开销控制在训练总时长的 5% 以内。

**第三层，节点级隔离。** 坏节点必须被踢出去，否则作业重启后还会被调度回同一台机器，反复失败。第 23 章讲怎么用污点和健康检查做到。

1.38 给 Job 加了一个有用的小功能：`PodFailurePolicyRule` 现在可以起名字（`name` 字段）。当带 `action: FailJob` 的规则命中时，Job 的失败条件消息里会带上规则名，这样「为什么失败」一眼能看出来，而不是所有失败都报同一个 `PodFailurePolicy`。

### 弹性训练

有些框架支持运行中改变 worker 数量。Kueue 支持弹性作业：改 `minCount`（或 `parallelism`）就能扩缩一个 gang 作业，`NonIndexed` 和 `Indexed` 模式都行。

但要清楚边界：**弹性训练需要框架配合**。PyTorch 的 elastic 模式会在 worker 变化时重新组网，很多自研训练脚本不支持这个。平台提供能力，框架不支持的话等于没有。上线前先确认业务用的框架版本。

### 自动扩缩容在 GPU 场景的边界

三个常见的自动扩缩容机制，在 GPU 平台上各有限制：

**HPA（按指标扩 Pod 副本）：** 对推理服务有用，`HPAScaleToZero` 自 1.37 起 Beta 且默认开启，可以缩到 0 省卡。但要注意冷启动：第 2 章算过，70B 模型从 1 GB/s 的存储加载要 140 秒。缩到 0 之后第一个请求要等两分多钟，除非做了预热或模型缓存。

**VPA（按用量调资源请求）：** 对 GPU 基本没用，因为 GPU 是整数资源，调不了。可以用在 CPU 和内存上，官方建议用 recommender 模式只给建议，不自动改。

**Cluster Autoscaler（加机器）：** 云上有用，自建机房没意义——机器就那么多。云上要注意 GPU 机器的扩容延迟通常以分钟计，而且经常遇到库存不足。Kueue 通过 `ProvisioningRequest` 这个准入检查和它对接：作业准入前先向自动扩缩容要一批机器，拿到了再放行，避免作业被调度到一半发现机器起不来。

### 在线推理和离线训练的潮汐

一个真实可行的省钱做法：推理流量白天高、夜里低，训练作业不在乎什么时候跑。用第 10 章的 cohort 让训练队列在夜里借用推理队列的闲置配额，白天推理流量上来时把借出去的配额抢回来。

要让它真正工作，三件事缺一不可：推理队列的 `reclaimWithinCohort` 设成 `Any`，训练作业有检查点（被抢占后能恢复），以及训练作业的优先级低于推理。

### 一个检查单

上线一类新的训练作业前，逐条确认：

- 成组调度开了吗？作业会不会半截启动？
- 拓扑约束设了吗？多机作业会不会被撒到不同机架？
- 检查点间隔定了吗？崩溃后最多损失多少小时？
- 被抢占时能恢复吗？抢占前有没有宽限期写检查点？
- 节点坏了会怎样？会不会反复调度回坏节点？
- 作业最长跑多久？有没有设上限防止死循环占着卡？

**交付物：** 挑一个你们最大的训练作业，按上面六条逐一回答，把不满足的项变成待办。

# 第四部分 多租户 {#part4}

## 第 12 章 隔离等级 {#ch12}

**学完能做什么：** 给出「这些租户该用哪一级隔离」的判断，并说清楚每一级挡得住什么、挡不住什么。

### 先问一个问题

设计多租户之前，先回答：**如果一个租户想攻击另一个租户，你的隔离挡不挡得住？**

很多平台的回答是「我们的租户都是自己人，不会这么干」。这个回答在内部团队之间成立，在对外服务时不成立，在跑第三方代码或客户提交的镜像时更不成立。隔离等级要按最坏情况选，而不是按日常情况选。

### 四级隔离

<div style="overflow-x:auto" markdown="1">

| 等级 | 边界 | 挡得住 | 挡不住 | 适合 |
| --- | --- | --- | --- | --- |
| 命名空间 | Kubernetes RBAC 和配额 | 误操作、资源抢占 | 容器逃逸、内核漏洞 | 互相信任的内部团队 |
| 节点池 | 物理机器 | 同机器上的侧信道、噪声邻居 | 共享的控制面和网络 | 部门之间、生产与测试 |
| 虚拟机 | 硬件虚拟化 | 容器逃逸 | 共享的物理网络和存储 | 外部客户 |
| 独立集群 | 整套控制面 | 几乎所有 | 共享的机房和身份系统 | 强合规要求 |

</div>

每升一级，隔离更强，利用率更低，运维成本更高。独立集群意味着每个租户的空闲资源都浪费在自己那一份里。

### 为什么容器不够

第 4 章列了两个 NVIDIA Container Toolkit 的容器逃逸漏洞。这类漏洞的共同点是：**一个能提交镜像的租户，有机会拿到宿主机权限**，进而看到同一台机器上其他租户的数据。这不是假设，CVE-2025-23266 的公开利用只需要三行 Dockerfile。

结论不是「容器没用」，而是：容器是防误操作的边界，不是防攻击的边界。租户之间有真实的信任边界时，至少要加一层虚拟化或物理隔离。

### 用户命名空间

`UserNamespacesSupport` 自 1.36 起 GA 并默认开启。在 Pod 上设 `hostUsers: false`，容器里的 root 映射成宿主机上的普通用户。这是一个便宜的加固：不改变架构，但把「容器里拿到 root」和「宿主机上拿到 root」分开了。

代价是有些需要真实特权的负载跑不了，GPU 场景下要实测验证驱动挂载是否正常。建议：新集群默认开启，遇到不兼容的负载再单独放行。

### GPU 层面的隔离

第 6 章讲的三种共享方式，隔离强度差别很大：

- MIG 是硬件隔离，不同实例的显存和计算单元物理分开。对外租户可以用。
- 时间片没有任何隔离，同一张卡上的进程能看到彼此的显存压力，一个 OOM 全部遭殃。只能给互相信任的用户用。
- MPS 介于两者之间，但官方文档标为实验性。

**一条硬规则：不同租户不共享同一张物理卡**，除非用 MIG。这是多租户设计里最容易被利用率指标诱惑着打破的一条。

### 怎么选

按这个顺序判断：

1. 租户之间是否存在真实的信任边界（不同公司、不同法律实体、合规要求）？是则至少虚拟机级。
2. 租户能否提交任意镜像或代码？能则至少节点池级，并且不共享物理卡。
3. 数据是否有分级（客户数据、个人信息）？有则存储和网络也要分开，不只是计算。
4. 以上都否？命名空间级够用，把精力放在配额和 RBAC 上。

**交付物：** 列出你们平台的所有租户，标注每一对租户之间的信任关系，给出隔离等级结论和理由。

## 第 13 章 租户基线 {#ch13}

**学完能做什么：** 写出一套「新租户入驻」的标准配置，一条命令生成，涵盖身份、配额、网络、存储。

### 为什么要基线

手工开租户的平台，三个月后一定会出现：有的租户没配额，有的租户能访问别人的服务，有的租户的 Pod 能跑特权容器。基线的作用是把「安全的默认值」变成不需要每次思考的东西。

### 五件套

一个新租户至少要有这五样东西。

**1. 命名空间和标签**

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: team-alpha
  labels:
    team: alpha
    pod-security.kubernetes.io/enforce: baseline     # 拒绝特权容器等
    pod-security.kubernetes.io/audit: restricted
    pod-security.kubernetes.io/warn: restricted
```

Pod 安全准入有三档：`privileged`（不限制）、`baseline`（挡住已知的提权途径）、`restricted`（强化加固）。GPU 负载通常能跑在 `baseline` 下，`restricted` 要实测，有些驱动挂载方式会被拒。先 `enforce: baseline` + `warn: restricted`，看告警决定能不能收紧。

**2. 身份和权限**

把团队的组绑到命名空间里的角色上，不要给集群级权限。GPU 平台上一个容易忽略的点：用户不应该有创建 `ResourceFlavor`、`ClusterQueue` 这类集群级对象的权限，否则他可以给自己加配额。

**3. 配额**

两层配额，作用不同：

```yaml
# Kueue 配额:管排队和借用
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: default
  namespace: team-alpha
spec:
  clusterQueue: team-alpha-cq
---
# 原生配额:兜底,防止绕过 Kueue 直接创建 Pod
apiVersion: v1
kind: ResourceQuota
metadata:
  name: hard-limit
  namespace: team-alpha
spec:
  hard:
    requests.nvidia.com/gpu: "40"     # 比 Kueue 配额略高,只作兜底
    requests.cpu: "500"
    requests.memory: 4Ti
    count/pods: "500"
```

扩展资源在 ResourceQuota 里只能写 `requests.` 前缀（第 3 章）。如果用 DRA，配额写法不同：按 DeviceClass 写 `requests.deviceclass.resource.kubernetes.io/<name>`，或者按 DeviceClass 上设的扩展资源名写。

**4. 网络**

默认拒绝，再逐条放行：

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: default-deny
  namespace: team-alpha
spec:
  podSelector: {}
  policyTypes: [Ingress, Egress]
---
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: allow-dns-and-same-namespace
  namespace: team-alpha
spec:
  podSelector: {}
  policyTypes: [Ingress, Egress]
  ingress:
  - from:
    - podSelector: {}          # 本命名空间内互通
  egress:
  - to:
    - podSelector: {}
  - to:                        # DNS
    - namespaceSelector:
        matchLabels:
          kubernetes.io/metadata.name: kube-system
    ports:
    - protocol: UDP
      port: 53
```

未实测。注意一点：多机训练用 RDMA 时，流量可能走的是专用网卡而不是 Kubernetes 的 Pod 网络，NetworkPolicy 管不到。RDMA 网络的隔离要在交换机侧用分区或 VLAN 做，这是容易漏掉的一块。

**5. 存储**

每个租户一个独立的存储路径或桶，挂载时只给自己那一份。共享模型仓库用只读挂载。给 PVC 设配额，防止一个租户写满共享文件系统。

### 入驻和退场

入驻用模板生成，不要手写。退场比入驻更容易被忘记：

- 停止新作业（Kueue 的 `stopPolicy: Hold`），等运行中的作业结束。
- 导出或归档数据，确认保留期限。
- 删命名空间、队列、配额、存储路径。
- 吊销 API Key 和网关里的租户配置（第 16 章）。
- 保留账单数据到结算周期结束（第 21 章）。

**交付物：** 把上面五件套写成一个模板，用它开一个测试租户，然后用另一个租户的身份验证：能不能看到对方的 Pod、能不能访问对方的服务、能不能超配额。

## 第 14 章 安全加固 {#ch14}

**学完能做什么：** 列出 AI 平台特有的攻击面，给出对应的加固措施，并说清楚哪些风险只能靠架构而不是配置解决。

### AI 平台特有的攻击面

通用的 Kubernetes 加固这里不重复，只讲 GPU 平台多出来的部分。

<div style="overflow-x:auto" markdown="1">

| 攻击面 | 风险 | 加固 |
| --- | --- | --- |
| GPU 运行时 | 容器逃逸拿到宿主机权限 | 及时打补丁，跟踪 NVIDIA 安全公告 |
| 共享的 GPU | 同卡租户读到残留显存 | 不同租户不共享物理卡 |
| 模型文件 | 反序列化时执行任意代码 | 用 safetensors，扫描来路不明的权重 |
| 镜像 | 供应链投毒 | 私有仓库，签名验证，不直接拉公网镜像 |
| 依赖包 | 上游包被投毒 | 锁版本，内部镜像源，不在生产环境装包 |
| Notebook | 用户拿到交互式 shell | 独立节点池，严格的网络策略 |

</div>

### 模型文件的反序列化风险

PyTorch 的 `.pt`、`.bin` 这类格式底层是 Python 的 pickle，加载时会执行其中的代码。一个被改过的权重文件，加载的瞬间就能在 GPU 节点上执行任意命令。

平台层面的做法：

- 推荐并逐步强制使用 safetensors 格式，它只存张量数据，不执行代码。
- 从外部下载的模型先过一遍扫描，再进内部仓库。
- 加载外部模型的作业，放在隔离的节点池里，网络只允许访问必要的目标。

### 供应链：一个真实的例子

2026 年 3 月，LiteLLM 的 PyPI 包被投毒。两个版本（1.82.7 和 1.82.8）带有窃取凭据的代码，会收集环境变量、SSH 密钥、云厂商凭据、Kubernetes token 和数据库密码，加密后外传。两个版本在 PyPI 上存在约 40 分钟后被下架。官方说明里提到，攻击者绕过了正式的 CI/CD 流程，入口可能是 CI 中的一个扫描工具依赖。官方容器镜像因为锁定了依赖版本而不受影响。

这件事给平台的三条教训：

1. **锁版本，并且用镜像而不是 pip install。** 官方镜像没中招，正是因为它锁了依赖。
2. **生产环境不装包。** 运行时执行 `pip install` 的服务，等于把投毒窗口一直开着。
3. **凭据要能快速轮换。** 这次事故的处置动作是「轮换所有密钥」，如果你的平台做不到这件事，就只能干等。

### 凭据管理

GPU 平台上到处是凭据：模型仓库的token、对象存储的密钥、网关的 API Key、数据库密码。三条基线：

- 不写在镜像里，不写在 YAML 里，用 Secret 加外部密钥管理。
- 按租户隔离，一个租户的凭据泄露不影响其他租户。
- 能轮换。写一个演练脚本，定期验证轮换流程真的可用。

### 审计

至少记下这些事件，并且保证租户自己改不了日志：

- 谁创建、删除了作业和服务。
- 谁改了配额、队列、资源池。
- 谁访问了模型仓库里的哪些文件。
- 网关上每个 API Key 的调用记录（第 19 章）。

### 哪些事配置解决不了

诚实地说三件事：

**侧信道。** 同一台物理机上的租户，理论上可以通过功耗、时序等侧信道推测对方的负载特征。要彻底避免只能物理隔离。多数内部平台可以接受这个风险，对外服务要评估。

**零日漏洞。** 补丁只能防已知漏洞。假设 GPU 运行时还会出新的逃逸漏洞，在架构上留一层保护（虚拟机或独立节点池），比指望补丁及时更可靠。

**内部人员。** 平台管理员天然能看到所有租户的数据。靠审计和权限最小化降低风险，但消除不了。涉及敏感数据时，这件事要和合规团队一起定。

**交付物：** 对照本章的攻击面表，给你们的平台逐项打分（已加固、部分加固、未加固），未加固的列出原因和计划。

# 第五部分 模型服务与网关 {#part5}

## 第 15 章 推理服务的平台层 {#ch15}

**学完能做什么：** 为一个模型服务选对部署形态，设计模型分发和扩缩容策略，并说清楚冷启动时间从哪里来。

### 平台负责哪一半

推理引擎负责把一个模型在一组卡上跑快，那是[姊妹手册](/2026/12/29/llm-inference-handbook.html)的内容。平台负责其余的事：模型怎么上到节点、服务怎么扩缩容、滑动升级怎么不断流、多个模型怎么共享一批卡。

### 四种部署形态

<div style="overflow-x:auto" markdown="1">

| 形态 | 适合 | 代价 |
| --- | --- | --- |
| Deployment | 单卡或单机多卡的模型 | 最简单，生态最成熟 |
| LeaderWorkerSet | 跨机张量并行，一主多从 | 多一个组件，写作时 v1.0.0 |
| KServe | 需要标准化的推理服务 CRD | 约束更强，定制空间小 |
| llm-d | 大规模、PD 分离、KV 缓存感知路由 | 复杂度最高，需要团队投入 |

</div>

选择顺序：模型能在一台机器里装下就用 Deployment；必须跨机才用 LeaderWorkerSet；有多个团队反复部署模型、需要统一接口时考虑 KServe；规模大到要做 PD 分离和前缀缓存路由时再上 llm-d。

### LeaderWorkerSet

跨机推理的问题是：一组 Pod 要一起起、一起死、一起扩。普通 Deployment 做不到，它把每个 Pod 当独立副本。LeaderWorkerSet 的模型是：一个 leader 带若干 worker 组成一个「副本」，扩缩容以这个整组为单位。

写作时 v1.0.0 的 CRD 已经是 `v1`，并且 CRD 里能看到它支持 PodGroup 级别的 DRA 资源声明（同一个 ResourceClaim 被组内所有 Pod 共享），对应第 5 章讲的 `DRAWorkloadResourceClaims`。

### 模型怎么到节点上

这是冷启动时间的主要来源。四种做法：

<div style="overflow-x:auto" markdown="1">

| 做法 | 启动速度 | 代价 |
| --- | --- | --- |
| 打进镜像 | 快（有镜像缓存时） | 镜像几十 GB，推送和拉取都慢，换模型要重打 |
| 对象存储下载 | 慢 | 第 2 章算过，140 GB 在 1 GB/s 下要 140 秒 |
| 共享文件系统 | 中等到快 | 多个 Pod 同时拉时有带宽上限 |
| 节点本地 NVMe 缓存 | 最快 | 要自己管缓存淘汰，节点换了就失效 |

</div>

Kubernetes 自 1.36 起 `ImageVolume` 已 GA，可以把模型打成一个独立镜像挂载进容器，而不必和应用镜像打在一起。这样换模型不用重打应用镜像，也能用上节点的镜像缓存。

实践上常用的组合：共享文件系统做权威源，节点本地做缓存，扩容时先命中本地。配合预热：流量来之前就把模型拉到候选节点上。

### 扩缩容

推理服务的扩容有两个延迟：调度到拿到 GPU（秒级，没卡时是无限），加载模型到就绪（十秒到分钟级）。两者相加就是流量激增时的响应时间。

所以 HPA 的阈值要按这个延迟倒推：如果扩一个副本要 2 分钟，那么等到 90% 负载才扩容已经晚了。两个常用做法：阈值设低（比如 60%）留出扩容时间，或者按队列长度而不是利用率扩容。

缩到 0 的判断：`HPAScaleToZero` 自 1.37 起 Beta 且默认开启。适合测试环境和低频模型，不适合有 SLO 承诺的在线服务，除非你能把冷启动压到秒级。

### 滑动升级

换模型版本或换引擎版本时，GPU 场景有一个特殊问题：**滑动升级需要额外的卡**。先起新副本再停旧副本，就要多一份资源。卡满的集群里，滑动升级会卡死。

三个做法：留出一份升级缓冲（第 9 章的突发余量）；用 `maxUnavailable` 允许先停后起，接受短暂的容量下降；或者分批升级，一次只换一小部分。

### 多模型共享

很多平台会遇到：几十个微调模型，每个请求量都不大，每个占一张卡太浪费。三种解法：

1. **LoRA 适配器共享底座。** 一个底座模型加多个轻量适配器，引擎层支持。性价比最高，前提是模型都是同一底座的微调。
2. **MIG 切小。** 每个模型一个 MIG 实例，隔离好，但显存档位固定。
3. **按需加载。** 模型不常驻，有请求时加载。代价是第一个请求的延迟。

网关层要配合第一种做法：把请求路由到已经加载了对应适配器的实例上，这是第 17 章推理感知路由的一个核心场景。

**交付物：** 为你们最重要的一个推理服务写出：部署形态、模型分发方式、冷启动时间实测值、扩容阈值、升级策略。

## 第 16 章 模型网关原理 {#ch16}

**学完能做什么：** 说清楚网关必须承担的六件事，并知道每一件做不好会出什么问题。

### 为什么需要网关

没有网关时，每个业务方直连模型服务。四个必然的后果：算不出谁用了多少；一个业务方突发流量把服务打挂，所有人跟着遭殃；换模型要所有业务方改配置；凭据散在各个业务方手里，注销不掉。

### 六件事

<div style="overflow-x:auto" markdown="1">

| 职责 | 做什么 | 做不好的后果 |
| --- | --- | --- |
| 鉴权 | 认出谁在调用 | 算不出账，出事查不到人 |
| 授权 | 这个 key 能用哪些模型 | 测试 key 调用昂贵模型 |
| 限流 | 按租户限速 | 一个人把服务打挂 |
| 路由 | 选哪个后端实例 | 热点实例过载，别的空着 |
| 降级 | 后端坏了怎么办 | 单点故障变全局故障 |
| 计量 | 记下每次调用的 token | 月底出不了账单 |

</div>

### 鉴权和密钥

最常见的做法是虚拟密钥：网关发给业务方一个 key，映射到租户、配额和可用模型列表。真实的上游凭据只存在网关里。

四个要点：密钥要能单独吊销；存哈希而不存明文；要有过期时间；要能带元数据（属于哪个团队、哪个项目），否则账单只能算到 key 而算不到人。

验证失败要返回 401，并且错误信息不能泄露内部结构。这是一条实测：用一个错误的 key 调 LiteLLM 1.115.1，在没配数据库的情况下返回的是 `401`，消息体明确说明 key 不匹配主密钥且没有配置数据库来查虚拟密钥。这种提示对调试友好，但在生产环境里应该收紧。

### 限流：为什么要按 token 而不是请求数

一个请求可能输出 10 个 token，也可能输出 4000 个，对 GPU 的占用相差两个数量级。按 QPS 限流拦不住真正的资源滥用，所以市面上的 AI 网关都用 TPM（每分钟 token 数）。

难点在于：**请求到达时输出长度还不知道**。常见做法是按 `max_tokens` 预扣，请求结束后按实际用量补差。这就要求网关强制每个请求带 `max_tokens`，或者给个默认上限。没有上限的请求无法预扣，也就无法真正限流。

多副本网关需要共享计数。LiteLLM 的生产指南明确要求：超过一个实例时要用 Redis 7.0 以上，`general_settings.coordination_redis` 就是给 key、用户、团队级限流和并发限制用的。每个副本各算各的，实际速率就是配额乘以副本数。

### 路由和降级

最小可用的路由策略是随机或轮询，配上重试和降级。这一套我在本地实测过，用 LiteLLM 1.115.1 配三个模拟后端（实测）：

```yaml
model_list:
  - model_name: chat-small
    litellm_params: {model: hosted_vllm/qwen-small, api_base: http://backend-a/v1, api_key: none}
    model_info: {id: pool-a}
  - model_name: chat-small
    litellm_params: {model: hosted_vllm/qwen-small, api_base: http://backend-b/v1, api_key: none}
    model_info: {id: pool-b}
  - model_name: chat-backup
    litellm_params: {model: hosted_vllm/qwen-backup, api_base: http://backend-c/v1, api_key: none}
    model_info: {id: pool-c}
router_settings:
  routing_strategy: simple-shuffle
  num_retries: 2
  allowed_fails: 2          # 连续失败几次后进冷却
  cooldown_time: 30         # 冷却多少秒
  fallbacks: [{"chat-small": ["chat-backup"]}]
```

实测结果：

- 正常情况下 40 次请求，两个后端各 20 次，分布均匀。
- 把后端 A 设成失败后，40 次请求里 39 次落到 B，1 次落到降级模型 C，没有一次返回错误。冷却机制生效了。
- 把 A 和 B 都设成失败后，20 次请求全部走降级模型，响应头 `x-litellm-attempted-fallbacks: 1`。

这组响应头在排障时很有用：`x-litellm-model-id` 说落到了哪个后端，`x-litellm-attempted-retries` 和 `x-litellm-attempted-fallbacks` 说重试和降级次数，`x-litellm-response-duration-ms` 和 `x-litellm-overhead-duration-ms` 分开统计总耗时和网关自身开销。把这几个头透出给业务方，排障时能省很多来回。

### 降级的边界

降级到小模型要谨慎：业务可能没有对应的容错。一个依赖结构化输出的业务，降级到能力弱的模型后可能返回格式错误的结果，比直接报错更难排查。降级策略要和业务方一起定，并且在响应里标明本次是降级结果。

### 计量的难点在流式

非流式请求的响应体里有 `usage` 字段，直接读就行。流式请求默认**不带** usage，要在请求里加 `stream_options: {"include_usage": true}`，最后一个 chunk 才会带上。

这是账单对不上的头号原因。网关应该强制打开这个选项，而不是指望业务方自己加。第 19 章展开讲计量。

**练习：** 用你们的网关做一次故障演练：把一个后端停掉，记录多久后流量完全避开它、期间有多少请求失败、恢复后多久流量回来。

## 第 17 章 推理感知路由 {#ch17}

**学完能做什么：** 说清楚为什么普通负载均衡对 LLM 不好用，并用 Gateway API Inference Extension 的 `InferencePool` 描述一组模型服务。

### 普通负载均衡错在哪

轮询和最少连接数都假设一件事：**每个请求对后端的压力差不多**。对 LLM 这个假设不成立，有三个原因：

1. **请求长度相差极大。** 输出 10 个 token 和 4000 个 token 的请求，占用时间差百倍。连接数相同不代表负载相同。
2. **KV 缓存是有状态的。** 同一个对话的后续请求落到同一个实例上，前缀缓存命中，首字延迟大幅下降；落到别的实例就要重算。
3. **排队深度才是真实负载。** 实例内部的等待队列长度、KV 缓存占用率，都不会反映在 TCP 连接数上。

结果是：平均分配的流量，实际负载很不均衡。有的实例排长队，有的空转。

### Gateway API Inference Extension

这是 Kubernetes SIG 的项目，把一个支持 Envoy 外部处理（ext-proc）的网关升级成「推理网关」。写作时 v1.6.2。

两个概念：

- **InferencePool：** 一组提供同一模型服务的 Pod。CRD 已经是 `v1`，API 组是 `inference.networking.k8s.io`。
- **Endpoint Picker（EPP）：** 数据面组件，拦住请求，根据后端上报的指标（队列长度、KV 缓存状态、已加载的 LoRA 适配器）挑一个最合适的 Pod。

```yaml
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: qwen-pool
  namespace: serving
spec:
  selector:
    matchLabels:
      app: qwen-server
  targetPorts:
  - number: 8000
  endpointPickerRef:
    name: qwen-epp
    port:
      number: 9002
    failureMode: FailClose     # EPP 挂了就拒绝请求，默认值
```

未实测，字段按 v1.6.2 的 CRD 定义写成。几个从 CRD 里读到的细节：`selector` 只能匹配同命名空间的 Pod；`failureMode` 默认 `FailClose`；`appProtocol` 支持 `http` 和 `kubernetes.io/h2c`。

### 一个重要的仓库变动

从 v1.6.0 起，EPP 和 Body Based Router 等组件已经移到 llm-d 的仓库（`llm-d/llm-d-router` 和 `llm-d/llm-d-inference-payload-processor`），原仓库只保留轻量 EPP（lwepp，用于一致性测试）和 `InferencePool` API。同时，`InferenceObjective` 和 `InferenceModelRewrite` 这两个 alpha API 在 v1.6.0 被移除。

对平台的含义：跟着文档装时要看清楚自己装的是哪个仓库的组件，老教程里的 YAML 可能已经对不上号。

### 是否值得上

推理感知路由有真实收益，但它增加了一个必须高可用的数据面组件。四个判断条件，满足两个以上再考虑：

- 同一模型有 5 个以上实例。实例少时路由算法的收益有限。
- 请求长度差异大。都是短请求时，轮询已经够好。
- 有大量多轮对话或公共前缀（系统提示词、RAG 文档），前缀缓存命中率是关键指标。
- 一个底座模型带多个 LoRA 适配器（第 15 章）。

否则，第 16 章的普通网关加随机路由更值得。少一个数据面组件，少一层故障。

**练习：** 统计你们最大的模型服务一天的请求，算出输出长度的 p50 和 p99，和实例数一起对照上面四条，得出要不要上推理感知路由的结论。

## 第 18 章 网关选型与实操 {#ch18}

**学完能做什么：** 选定一个网关方案，知道它的生产部署要点，并能设计一个对外不断流的升级流程。

### 三类方案

<div style="overflow-x:auto" markdown="1">

| 方案 | 定位 | 适合 |
| --- | --- | --- |
| LiteLLM | 应用层网关，租户和计费功能丰富 | 多模型、多供应商、要计费 |
| Envoy AI Gateway | 基于 Envoy Gateway 的 AI 网关 | 已有 Envoy 体系，要两层网关 |
| 自研 | 完全可控 | 需求特殊，有人长期维护 |

</div>

Envoy AI Gateway（写作时 v1.0.0）的文档描述了一个两层模式：一层网关做统一入口、鉴权和全局限流，二层网关做自托管模型的精细控制，并与第 17 章的 EPP 配合。这个分层思路本身值得借鉴，即使不用它。

### 自研的真实成本

自研网关看起来就是一个反向代理，实际上要处理：流式转发和客户端断开、token 计数的准确性、多副本共享限流状态、重试和幂等、每个供应商的协议差异。建议：除非有明确的、现有方案做不到的需求，先用成熟方案，把精力放在计量和计费这些和业务强绑定的部分。

### 生产部署要点

以 LiteLLM 的官方生产指南为例，里面几条是通用的：

<div style="overflow-x:auto" markdown="1">

| 项 | 建议 | 为什么 |
| --- | --- | --- |
| 副本与进程 | Kubernetes 上一个 Pod 一个 worker，靠加 Pod 扩容 | 多 worker 在容器里难管理 |
| 共享状态 | 超过一个实例就上 Redis 7.0+ | 限流和配额要共享计数 |
| 数据库连接 | 连接池上限 = 数据库最大连接 ÷（实例数 × worker 数） | 不算会把数据库连满 |
| 写账单 | 批量写（比如每 60 秒）而不是每请求写 | 单次写会把数据库压垮 |
| 错误日志 | 关掉写库的错误日志 | 上游持续报错时会写爆表 |
| 日志级别 | 生产用 ERROR，JSON 格式 | 高 QPS 下日志本身就是负担 |
| 自动扩容 | 按请求速率和 token 速率，不只看 CPU | 网关瓶颈常在连接而非 CPU |

</div>

### 供应链纪律

第 14 章讲过 LiteLLM 的投毒事件。落到网关运维上是三条具体纪律：用官方容器镜像而不是 `pip install`；锁定具体版本号并记录哈希；密钥能在小时级内全量轮换。

### 升级不断流

网关是单点：它挂了，所有模型服务都不可用。四条：

1. 至少三个副本，跨节点打散。
2. 就绪探针要真正检查依赖（数据库、Redis），而不是只返回 200。
3. 配置变更走滑动升级，不要原地重载。
4. 数据库迁移和应用升级分开做，先跑向后兼容的迁移，再换应用。

### 给业务方的接口纪律

网关一旦上线，它的接口就是契约。四条建议：用 OpenAI 兼容格式（生态工具最多）；模型名用逻辑名而不是物理名，这样换后端不影响业务；限流和超配额的错误码、响应头固定下来并写进文档；废弃一个模型名要给过渡期并提前通知。

**交付物：** 为你们的网关写一页运维手册：副本数和资源配置、依赖的中间件、升级步骤、回滚步骤、发给业务方的接口文档链接。

# 第六部分 计量与计费 {#part6}

## 第 19 章 计量 {#ch19}

**学完能做什么：** 设计一套能对帐的计量数据模型，并知道哪几种情况会让数字对不上。

### 两种计量

AI 平台要计两个完全不同的东西：

<div style="overflow-x:auto" markdown="1">

| 对象 | 单位 | 用于 | 数据来源 |
| --- | --- | --- | --- |
| GPU 占用 | 卡·小时 | 训练、开发、自托管推理 | Kubernetes 事件和指标 |
| token 用量 | token 数 | 调用模型服务 | 网关日志 |

</div>

两者不能混。一个占着 8 张卡但没人调用的推理服务，token 计量是 0，但 GPU 成本是真实发生的。平台要同时记这两本账，第 20 章才能把它们对起来。

### GPU 占用怎么记

最简单的口径：按 Pod 的生命周期算。Pod 请求了几张卡，从调度成功到终止经过了多少秒，乘起来就是卡·秒。

四个容易漏掉的细节：

1. **按请求量还是使用量？** GPU 是排他分配的，占着不用也别人用不了，所以**按请求量**。这和 CPU 不同。
2. **启动和清理时间算不算？** 拉镜像、加载模型期间卡已经被占用。应该算，从节点绑定开始。
3. **MIG 实例怎么折算？** 一个 1g.10gb 不是一张卡。按档位定比例系数，比如 1g.10gb 算 1/7 张卡。
4. **被抢占的那部分算不算？** 建议算，但在账单上分开列示，否则用户会觉得被重复收费。

### token 怎么记

每一次调用记一条，至少包含：请求 ID、租户、API Key、模型、开始时间、输入 token、输出 token、缓存命中的 token、状态。

四个容易计错的地方：

**流式请求。** 第 16 章说过：默认不带 usage，必须在请求里加 `stream_options: {"include_usage": true}`。网关应该强制加上，不要指望业务方。

**客户端中途断开。** 用户关了页面，GPU 已经算了一半。网关必须在连接断开时也记一条，按已经产出的 token 数计，并标成不同的状态。这是自研网关最容易漏的一点。

**上游失败。** 5xx 的请求不该收费，但要记录，否则排障时找不到痕迹。记下来，计价时跳过。

**缓存命中。** 前缀缓存命中的 token 消耗的算力远低于重算。如果你的定价要体现这一点，就要单独记录这一列。

### 三个设计原则

**第一，每条记录要有唯一 ID。** 重试和重放不能造成重复计费。用请求 ID 做主键，写入时冲突就忽略。

**第二，计量和计价分开。** 计量只记用量和时间，不存金额。价格改了要能重算历史，价格表带生效时间。把金额写死在计量表里，一次调价就毁掉历史数据。

**第三，先写本地再汇总。** 网关每个请求都直接写数据库，高峰时数据库先挂。LiteLLM 的生产指南建议批量写（比如每 60 秒），这是通用的做法。代价是崩溃时丢失窗口内的数据，要在可靠性和吞吐之间权衡。

### 数据模型

```sql
-- 计量：只记用量，不存金额
CREATE TABLE usage_event (
  request_id        text PRIMARY KEY,     -- 幂等的根本
  tenant_id         text NOT NULL,
  api_key_id        text NOT NULL,
  model             text NOT NULL,
  started_at        timestamptz NOT NULL,
  prompt_tokens     integer NOT NULL,
  cached_tokens     integer NOT NULL DEFAULT 0,
  completion_tokens integer NOT NULL,
  status            text NOT NULL         -- ok / client_disconnected / upstream_error
);

-- 价格：带生效时间，可以重算历史
CREATE TABLE price (
  model              text,
  valid_from         timestamptz,
  input_per_1k       bigint NOT NULL,     -- 微元，整数，不用浮点
  output_per_1k      bigint NOT NULL,
  PRIMARY KEY (model, valid_from)
);

-- GPU 占用：和 token 分开记
CREATE TABLE gpu_usage (
  pod_uid     text PRIMARY KEY,
  tenant_id   text NOT NULL,
  gpu_count   numeric NOT NULL,           -- MIG 实例是小数
  gpu_model   text NOT NULL,
  bound_at    timestamptz NOT NULL,
  ended_at    timestamptz
);
```

未实测。两个设计点值得说明：金额用整数微元而不是浮点，因为浮点累加会出现尾差，对帐时解释不清；`status` 列让客户端断开和上游失败能在计价时区分对待。

### 怎么验证计量是对的

上线前做三个校对：

1. **和上游对。** 把网关记的 token 数和推理引擎自己的指标对一天，差异应该在千分之一以内。
2. **和容量对。** 把 GPU 占用记录汇总成每小时卡数，和集群总卡数对比，不应超过 100%。超了说明有重复计算，常见原因是 MIG 折算错了或 Pod 重建没去重。
3. **和用户对。** 找一个业务方，把一周的明细给他们自己核。这一步最容易发现系统性偏差。

**交付物：** 把你们现在的计量数据导一天出来，按本章的三个校对各做一遍，记下差异率和原因。

## 第 20 章 成本与定价 {#ch20}

**学完能做什么：** 算出你们一张卡一小时的真实成本和每百万 token 的成本，并设计一套内部定价。

### 一张卡一小时多少钱

成本有两块：硬件折旧和运行开支。用第一部分给的公式：

```text
C_gpu·h = (P ÷ (Y × 8760 × G) + (W × PUE × e) ÷ G)(1 + o)
```

一个算例（**输入全是假设值**，每家公司差别很大）：整机 30 万美元，8 张卡，4 年折旧，整机功耗 10.2 kW，PUE 1.3，电价 0.10 美元每度，网络存储人力等摊销按 30%：

<div style="overflow-x:auto" markdown="1">

| 项 | 每卡·小时 |
| --- | --- |
| 硬件折旧 | 1.07 美元 |
| 电力（含制冷） | 0.17 美元 |
| 合计（含 30% 摊销） | **1.61 美元** |

</div>

计算值。注意一件事：这是**持有成本**，不是**使用成本**。卡闲着也在折旧。按实际利用率折算：

<div style="overflow-x:auto" markdown="1">

| 平均利用率 | 每实际使用卡·小时成本 |
| --- | --- |
| 30% | 5.36 美元 |
| 50% | 3.21 美元 |
| 70% | 2.30 美元 |

</div>

计算值。这张表是平台投入的最好论据：把利用率从 30% 提到 70%，单位成本降了一半。调度、配额、潮汐复用这些工作的钱，就是从这里出来的。

### 每百万 token 多少钱

```text
C_1M = (C_gpu·h × 10^6) ÷ (3600 × T × U)
```

按上面的 1.61 美元每卡·小时，假设单卡每秒输出 2000 个 token：

<div style="overflow-x:auto" markdown="1">

| 平均利用率 | 每百万输出 token 成本 |
| --- | --- |
| 30% | 0.74 美元 |
| 50% | 0.45 美元 |
| 70% | 0.32 美元 |

</div>

计算值。单卡吞吐 T 是假设值，它取决于模型大小、量化方式、批大小和上下文长度，必须用你们自己的压测数据替换（怎么压测见[姊妹手册](/2026/12/29/llm-inference-handbook.html)）。换一个 T，结论就变。

这个数字的用处是和外部 API 比价。注意比较时要把人力、运维、容量风险都算进来，否则自建永远看起来更便宜。

### 内部定价的四种做法

<div style="overflow-x:auto" markdown="1">

| 做法 | 怎么算 | 适合 | 问题 |
| --- | --- | --- | --- |
| 不收费 | 只统计不出账 | 初期、单一业务线 | 没人在乎浪费 |
| 分摊 | 按用量比例分总成本 | 内部成本中心 | 月底才知道单价，无法预算 |
| 固定单价 | 提前定一个价 | 大多数平台 | 利用率波动时盈亏波动 |
| 市场价 | 对标外部 API | 要证明自建划算 | 外部降价时很被动 |

</div>

大多数内部平台适合固定单价：按目标利用率（比如 60%）算出单价，每季度调一次。理由是业务方能做预算，而这是内部计费最大的价值。

### 定价要回答的五个问题

1. 按 token 还是按卡·小时？调用共享服务按 token，独占资源按卡·小时。
2. 输入和输出同价吗？输出贵得多，一般按几倍定。
3. 缓存命中打折吗？打折能激励业务方把公共前缀放前面，对平台有实实在在的好处。
4. 优先级差异定价吗？可被抢占的低优先级作业给折扣，是提高利用率的有效手段。
5. 空跑收费吗？一个没人调用的推理服务占着 8 张卡，按 GPU 占用收费才能让业务方主动下线。

### 一条经验

定价的作用不是收钱，是改变行为。内部平台收的都是账面上的钱，但一旦业务方看到「我们部门上月花了 12 万」，行为就会变：空跑的服务会被关掉，没必要的长上下文会被优化。这比任何技术手段都有效。

**交付物：** 用你们真实的采购价、电价、PUE 和压测数据，把本章两个公式重算一遍，得出你们的卡·小时成本和每百万 token 成本。

## 第 21 章 账单系统 {#ch21}

**学完能做什么：** 设计一套能承受重试、崩溃和争议的账单流程。

### 四个阶段

账单系统分四步，每步的失败模式不同：

1. **计量（metering）：** 记用量。失败模式是漏记和重复记。
2. **计价（rating）：** 用量乘价格。失败模式是价格生效时间算错。
3. **聚合：** 按租户和周期汇总。失败模式是时区和周期边界。
4. **出单：** 生成账单。失败模式是出完账单后数据还在变。

### 幂等：最重要的一条

网关会重试，进程会崩溃，消息队列会重投。没有幂等，一次故障就能让某个租户的账单翻倍。

做法很简单：用请求 ID 做主键，写入时冲突就忽略。要点是这个 ID 必须在**请求入口处**生成，而不是写库时生成，否则重试会带来新 ID。把它也放在响应头里（比如 `x-request-id`），排障和客服都用得上。

### 预算控制：并发下的超支

预算检查看起来简单：查余额，够就放行。实际上这里有一个竞态条件：100 个并发请求同时查余额，都看到「还剩 10 元」，都放行，最后花了 100 元。

两种解法：

**预扣。** 请求开始时按最大可能花费占住一笔（`max_tokens` 算出来的上限），结束时按实际用量结算并释放占位。关键是查余额和占位要在**同一条语句**里完成，例如一条带条件的 `UPDATE ... WHERE spent + held + 本次预扣 <= budget`，靠数据库的行级锁把并发串行化。分两步先查再更新的写法挡不住并发。

**软限制。** 接受超支一点，异步检查，超了就停服务。实现简单，延迟低，适合内部平台。LiteLLM 文档里对它的预算预留机制也说得很直白：它降低并发超支，但不使预算成为硬天花板。

对内部平台，软限制通常够用；对外收费或预付费场景，必须预扣。

### 错误码要区分

两种拒绝的含义完全不同，业务方的处理也不同：

- **限流：** 请求太快，等一会儿再试。给 429，带 `Retry-After`。这是可恢复的。
- **超预算：** 钱用完了，重试没用。没有行业统一的码，LiteLLM 用 422 配 `budget_exceeded`，有些实现用 402。选哪个都行，关键是**和限流分开**，并写进接口文档。

两者混用的后果：客户端的重试逻辑会对超预算请求无休止重试，把网关打满。

### 周期边界

三个具体问题，上线前必须定下来：

- **用谁的时区？** 建议全部用 UTC 存储，展示时转换。跨国团队用本地时区算周期，对账时会出现解释不清的差额。
- **跨周期的请求算哪边？** 按请求开始时间归属，简单且好解释。
- **迟到的数据怎么办？** 批量写入意味着账单关闭后可能还有数据流入。定一个宽限期（比如次月 3 日），过后计入下期。

### 争议处理

业务方说「这个月的账不对」时，你需要能在几分钟内拿出明细。三个准备：

1. **明细可查。** 按租户和时间段导出每一条调用，保留期要覆盖争议窗口。
2. **可重算。** 价格表带生效时间，计量数据不存金额（第 19 章），那么任何历史周期都能重算。
3. **有调整机制。** 确认是平台的错时，要有一个正式的减免流程，而不是直接改数据。改数据让账单失去可审计性。

### 一个实践顺序

完整账单系统很重，建议分三步上：

1. 先做计量和报表，不收费。让每个团队看到自己用了多少。这一步就能改变行为。
2. 加预算告警，超了发通知，不停服务。观察几个月，校准数据。
3. 最后才上硬限制和正式账单。

跳过前两步直接上硬限制，几乎一定会因为计量偏差而误杀正常业务。

**交付物：** 画出你们的账单流程图，标出每一步的幂等保障、失败时的行为、数据保留期。

# 第七部分 运营 {#part7}

## 第 22 章 可观测与 SLO {#ch22}

**学完能做什么：** 选对要监控的指标，定出能落地的 SLO，并知道为什么 GPU 利用率这个数字会骗人。

### 四层指标

<div style="overflow-x:auto" markdown="1">

| 层 | 关键指标 | 数据源 |
| --- | --- | --- |
| 业务 | 请求成功率、首字延迟、排队时长 | 网关日志 |
| 平台 | 配额使用率、待调度作业数、准入延迟 | Kueue 指标 |
| 调度 | 节点碎片率、抢占次数、调度失败 | kube-scheduler 指标 |
| 硬件 | GPU 忙闲、显存、温度、XID 错误 | DCGM Exporter |

</div>

最常见的错误是只监控最底一层。GPU 温度正常、利用率 90%，而用户的作业已经排了两小时队，这种情况在平台上很常见。

### 利用率为什么骗人

三个完全不同的「利用率」常被混用：

1. **分配率：** 多少张卡被 Pod 占着。容量规划用这个。
2. **设备忙闲：** `nvidia-smi` 里的利用率。它只说「过去一段时间里有没有 kernel 在跑」，哪怕只用了 1% 的计算单元也算 100%。
3. **真实吞吐：** 每秒产出多少 token，或者训练每秒走多少样本。这才是业务关心的。

要看真实忙闲就用 DCGM 的剖析指标，SM 活跃度（`DCGM_FI_PROF_SM_UTIL_RATIO`）说有多少 SM 真在干活，张量核活跃度（`DCGM_FI_PROF_TENSOR_UTIL_RATIO`）说矩阵计算单元的利用情况，显存带宽利用率（`DCGM_FI_PROF_DRAM_UTIL_RATIO`）对推理尤其重要——解码阶段通常受显存带宽限制。

一个典型的诊断：设备忙闲 100%、SM 活跃度 15%、张量核活跃度 3%，说明 GPU 在做些什么但没做正事，通常是批太小、数据加载卡住或 CPU 处理成了瓶颈。

### DCGM Exporter 的默认指标

DCGM Exporter 自带一份默认指标表，大部分行是注释掉的，默认开启的包括：时钟、温度、功耗、PCIe 重试、设备和显存利用率、显存容量和占用、XID 错误、NVLink 吞吐、行重映射计数，以及几个剖析指标。

要打开的几个（默认注释掉了）：SM 活跃度、SM 占用率、ECC 错误计数、节流时长。这几个在排障时是关键证据。

### 怎么定 SLO

SLO 要满足三个条件：用户关心、能测量、你能控制。四个常用的：

<div style="overflow-x:auto" markdown="1">

| SLO | 对象 | 例子 |
| --- | --- | --- |
| 推理可用性 | 在线服务 | 99.9% 的请求成功 |
| 推理延迟 | 在线服务 | 首字延迟 p95 &lt; 1 秒 |
| 排队时长 | 训练作业 | p90 &lt; 30 分钟 |
| 节点可用率 | 整个集群 | 月度可用 GPU 比例 &gt; 97% |

</div>

错误预算把 SLO 变成可执行的东西：

```text
B_min = (1 − A) × 30 × 24 × 60
```

<div style="overflow-x:auto" markdown="1">

| 可用性目标 | 30 天允许不可用 |
| --- | --- |
| 99% | 432 分钟 |
| 99.5% | 216 分钟 |
| 99.9% | 43 分钟 |
| 99.95% | 22 分钟 |
| 99.99% | 4.3 分钟 |

</div>

计算值。这张表的用处是让承诺变得具体：承诺 99.99% 意味着一个月只能挂 4 分钟。滑动升级一次就可能超。先算清楚再承诺。

### 一套最小监控

上线第一天至少要有：

- **网关侧：** 请求数、错误率（按状态码分）、首字延迟分位数、按租户的 token 速率。
- **队列侧：** 每个 ClusterQueue 的已用配额、待准入作业数、准入等待时长。
- **节点侧：** 可调度 GPU 数、XID 错误、行重映射、温度超限。
- **成本侧：** 每个租户的卡·小时和 token 用量（第 19 章）。

告警只给两类：已经影响用户的（SLO 快破了），和即将影响用户的（硬盘快满、证书快过期）。其他进报表，不要进告警。

**练习：** 把你们集群里一个利用率显示很高的作业找出来，看它的 SM 活跃度和张量核活跃度，判断它是真忙还是假忙。

## 第 23 章 故障与节点健康 {#ch23}

**学完能做什么：** 估算你们集群每天会坏几张卡，设计一套自动隔离和修复流程。

### 先算一笔账

GPU 卡会坏，这不是异常而是常态。规模上去之后，故障频率是可以估算的：

```text
P = 1 − (1 − p)^N
```

假设单卡平均无故障时间是 5 年（假设值，要用你们自己的运维数据替换）：

<div style="overflow-x:auto" markdown="1">

| 集群规模 | 每天至少坏一张的概率 | 每周预期故障卡数 |
| --- | --- | --- |
| 512 卡 | 24% | 2 张 |
| 1024 卡 | 43% | 3.9 张 |
| 4096 卡 | 89% | 15.7 张 |

</div>

计算值。对长时间跑的训练作业，更直观的说法是平均多久被打断一次：

<div style="overflow-x:auto" markdown="1">

| 作业规模 | 平均无故障运行时间 |
| --- | --- |
| 256 卡 | 171 小时 |
| 1024 卡 | 43 小时 |
| 4096 卡 | 11 小时 |

</div>

计算值。这张表直接决定了检查点间隔：如果平均 11 小时被打断一次，检查点间隔就不能是 12 小时。

### 怎么发现坏卡

四类信号，按严重程度排：

<div style="overflow-x:auto" markdown="1">

| 信号 | 含义 | 处理 |
| --- | --- | --- |
| XID 错误 | GPU 驱动报的硬件或驱动异常，带编号 | 按编号分类，部分需立即隔离 |
| 不可纠正 ECC 错误 | 显存出错且无法自动修复 | 隔离，进维修 |
| 行重映射失败或待定 | 显存坏块的备用行用完或重映射挂起 | 需要重启或更换 |
| 温度持续超限 | 散热问题 | 查机房，不一定是卡的问题 |

</div>

DCGM Exporter 的默认指标里就有 XID 错误和行重映射计数，ECC 计数需要手动打开。

### 自动隔离

发现坏卡后，流程应该是自动的，否则半夜出问题没人处理，作业会反复调度回这台机器反复失败：

1. 检测到严重信号。
2. 给节点打污点，阻止新作业进来。
3. 已有作业：推理服务先扩新副本再驱逐，训练作业触发检查点后驱逐。
4. 进维修队列，开工单。
5. 修复后跑验证（DCGM 的诊断工具），通过才去污点。

第 5 步容易被省掉，结果是没修好的机器回到池里，下一个作业又挂。验证通过才能回池，这条要写进流程。

### Kubernetes 层面的配合

两个机制值得用：

- **设备健康状态：** `ResourceHealthStatus` 功能门自 1.36 起 Beta 且默认开启，设备不健康时会反映在 Pod 状态里，而不是让用户自己猜。
- **设备污点：** DRA 的 `DRADeviceTaints` 自 1.37 起 GA，可以给单个设备而不是整台机器打污点。一台机器上坏一张卡时，其他七张还能用。

### 维修池和容量

第 9 章说要给维修留 5% 余量，这个数字现在可以校准：用你们过去半年的工单，算出平均同时在修的机器数和平均修复时长。如果平均修复要三天，每周坏两台，那么稳态下大约有 1 到 2 台一直在修。

### 不要做的事

两个常见错误：

**把所有 XID 都当成硬件故障。** 有些 XID 是应用层造成的（比如非法内存访问），换卡没用。按编号分类，分不清的先观察。

**故障后立即重启作业。** 如果不先隔离坏节点，作业可能被调度回同一台机器，反复失败浪费更多资源。先打污点，再重启。

**交付物：** 用你们过去半年的故障工单算出单卡平均无故障时间，重算本章两张表，得出你们的检查点间隔建议和维修余量。

## 第 24 章 容量与变更管理 {#ch24}

**学完能做什么：** 定出扩容触发线，并建一套不出事故的升级流程。

### 什么时候该扩容

不要等到卡不够用才开始采购，GPU 的交货周期通常以月计。三个触发信号，哪个先到算哪个：

1. **分配率持续超过 85%。** 包装碎片会让最后 15% 很难用上，特别是多卡作业。
2. **排队时长 p90 超过 SLO。** 用户感受到的指标，比利用率更直接。
3. **已知的业务增长。** 新模型上线、新团队入驻，提前一个采购周期准备。

### 容量模型

最简单的可用模型：把需求换算成卡数，再除以目标利用率。

- **训练：** 每月计划跑多少个作业，每个多少卡·小时，加起来除以月小时数。
- **推理：** 峰值每秒 token 需求除以单卡吞吐，再乘上冗余系数。
- **开发：** 活跃人数乘以人均卡数，乘上并发系数（很少所有人同时用）。

第 25 章有完整算例。

### 变更分类

AI 平台的变更比普通集群危险，因为一个训练作业可能已经跑了三天。按影响分类：

<div style="overflow-x:auto" markdown="1">

| 类别 | 例子 | 要求 |
| --- | --- | --- |
| 无感 | 改配额、加节点 | 随时做 |
| 滑动 | 网关升级、推理服务换版 | 滑动升级，可回滚 |
| 有损 | 驱动升级、MIG 重切、节点重启 | 先排空节点，分批做 |
| 全局 | 升级 Kubernetes、换调度器 | 评审、演练、维护窗口 |

</div>

### 升级检查单

本书里出现过好几个「升级后起不来」的真实例子，汇总成检查单：

- [ ] 读每个跨越版本的发布说明，特别是「Action Required」一节。
- [ ] 检查被移除的功能门。配置里还留着已删除的功能门，组件会直接启动失败（Kueue v0.21 的例子）。
- [ ] 检查 CRD 版本。删除旧 API 版本的升级，要先跑迁移脚本并清理 `status.storedVersions`。
- [ ] 检查调度器配置。插件在哪些扩展点上注册可能变（1.38 的 `GangScheduling` 不再实现 `Permit`）。
- [ ] 检查被收紧的校验。例如 1.38 开始严格校验 IP 和 CIDR，带前导零的地址会被拒，模板里的旧值会让 Pod 重建失败。
- [ ] 在测试集群完整走一遍，包括回滚。
- [ ] 确认回滚路径。有些升级不可逆（数据库迁移、CRD 版本删除），要提前知道。
- [ ] 通知用户，给长作业留出保存检查点的时间。

### 版本节奏

Kubernetes 每个小版本大约一年支持期，一年三个版本。实践上的节奏建议：落后最新版一到两个小版本，每半年升一次。太激进踩坑，太保守会在支持期到期前被逼着连升两三个版本，风险更大。

GPU Operator、Kueue 这些组件要和 Kubernetes 版本对应起来管。维一张表：每个组件的当前版本、支持的 Kubernetes 范围、上次升级时间、下次计划。

### 变更窗口

GPU 平台的特殊性：没有真正的低峰。训练作业不分昼夜，夜间反而是批量作业的高峰。所以「凌晨做变更」这个习惯不一定成立。

更实用的做法：做有损变更前看队列里有什么，按节点池分批做，每批做完观察一段时间。把变更和第 9 章的资源池对齐，每次只动一个池，影响范围天然被限制。

**交付物：** 把上面的升级检查单改成你们的版本，下次升级时跑一遍，把踩到的坑补进去。

# 第八部分 设计案例 {#part8}

## 第 25 章 需求与容量计算 {#ch25}

**学完能做什么：** 从一组业务需求推出需要多少张卡、怎么分池，并说清楚每个数字是怎么来的。

### 这个案例的设定

接下来三章用同一个虚构案例，把全书的东西串起来。设定如下：

一家公司要建内部 AI 算力平台，服务三类用户：

- **产品团队**：一个对外的大模型 API，日均产出 20 亿输出 token，白天的峰值大约是日均的 3 倍。
- **研究团队**：每月跑 20 个训练或微调作业，平均每个 8000 卡·小时，最大的作业要 256 卡同时起。
- **工程团队**：60 个人做开发和调试，人均需要 1 张卡，但不会同时用。

要求：推理服务承诺 99.9% 可用、首字延迟 p95 小于 1 秒；训练作业排队 p90 小于 30 分钟；要能按团队出账。

### 第一步：把需求换算成卡数

**在线推理。** 日均 20 亿 token 摊到每秒是 23,148 token/s，峰值按 3 倍算是 69,444 token/s。假设单卡实测吞吐 2000 token/s（这个数要用你们自己的压测结果替换，它随模型、量化方式和批大小变化很大），峰值需要 34.7 张卡。再乘 1.3 的冗余系数覆盖故障和突发，得到 **45.1 张**。

**训练。** 每月 20 个作业乘 8000 卡·小时是 160,000 卡·小时。一个月有 720 小时，所以稳态需要 222.2 张卡。但队列不可能跑满——满了就意味着排队无限长——按 70% 的目标利用率反推，训练池要 **317.5 张**。

**开发。** 60 人乘 1 卡，并发系数按 30% 算，**18 张**。这个系数要观察实际使用情况校准。

**维修余量。** 第 23 章算过，这个规模每周会坏几张卡，加上平均修复时间，留 5%。

三项相加是 380.6 张，除以 0.95 得到 **400.6 张**。

### 第二步：向上取整到采购粒度

卡不能单买。一台服务器 8 张卡，400.6 张需要 51 台，但机架和网络通常按 4 台或 8 台一组交付，所以取 **52 台、416 张卡**。

分池如下：

<div style="overflow-x:auto" markdown="1">

| 池 | 卡数 | 说明 |
| --- | --- | --- |
| 在线推理 | 48 | 覆盖峰值并留冗余，不参与借用 |
| 训练 | 320 | 名义配额，可向开发池借 |
| 开发 | 24 | 可借出，优先级最低 |
| 维修余量 | 24 | 不进任何队列 |

</div>

按第 9 章的原则，推理池物理隔离（用节点池加污点），训练和开发在同一个 Cohort 里通过借用共享（第 10 章）。

### 第三步：算一笔成本账

用第 20 章的 1.61 美元/卡·小时（这个数要用你们自己的采购价和电价重算）：

- 全集群月成本：416 × 720 × 1.61 ≈ **48.2 万美元**
- 推理池月成本：48 × 720 × 1.61 ≈ **5.6 万美元**
- 分摊到 token：5.6 万 ÷ 600 亿 token ≈ **0.93 美元/百万输出 token**

计算值，相当于推理池平均利用率约 24%，可以和第 20 章那张表对照。最后这个数最有用：它是你和外部 API 报价对比的基准。如果外部报价低于 0.93 美元，自建在纯成本上不划算，得靠数据不出境、延迟可控或模型可定制这些理由来支撑。这个结论要在立项时说清楚，而不是上线半年后被财务问出来。

### 第四步：验算

三个检查，哪个不过就回去改：

1. **最大作业装得下吗？** 最大训练作业要 256 卡同时起。训练池 320 张，装得下，但同时只能跑一个这种作业，而且要靠 gang 调度（第 7 章）保证不会半开。如果业务要求同时跑两个，池子不够。
2. **推理池扛得住单节点故障吗？** 48 张卡是 6 台机器。坏一台少 8 张，剩 40 张，峰值需要 34.7 张，还够。坏两台剩 32 张，不够。所以 SLO 只能承诺到「单节点故障不影响服务」。
3. **排队目标达得到吗？** 训练池按 70% 利用率设计，但 70% 只是假设。上线后要用第 22 章的排队时长指标验证，如果 p90 超了 30 分钟，要么加卡，要么降目标利用率。

### 常见的算错

- **用平均值算推理容量。** 峰谷比很容易是 3 到 5 倍，按平均配卡，白天必然排队。
- **忘了目标利用率。** 需要 222 卡·小时就买 222 张卡，队列会永远排满。
- **把维修余量算进可用容量。** 结果是坏卡一多就超配。
- **单卡吞吐用厂商宣传值。** 要用你们自己的模型、自己的量化方式、自己的并发下压出来的数。

**交付物：** 把你们真实的三类需求代进上面四步，算出卡数、分池和每百万 token 成本，和当前的采购计划对一下差多少。

## 第 26 章 架构与关键决策 {#ch26}

**学完能做什么：** 画出平台的整体架构，并对每个关键选择给出理由和放弃的方案。

### 整体结构

接着第 25 章的案例，自下而上分五层：

<div style="overflow-x:auto" markdown="1">

| 层 | 组件 | 对应章节 |
| --- | --- | --- |
| 硬件与节点 | 52 台 8 卡服务器，GPU Operator 装驱动和插件 | 第 4、5 章 |
| 资源抽象 | DRA 为主，设备插件兜底；MIG 只在开发池用 | 第 5、6 章 |
| 调度与配额 | kube-scheduler 加 gang 调度，Kueue 管队列和借用 | 第 7 到 11 章 |
| 服务与网关 | 推理服务用 LeaderWorkerSet，入口用 Gateway API 加推理扩展 | 第 15 到 18 章 |
| 计量与运营 | DCGM 加网关日志，落到计费库 | 第 19 到 24 章 |

</div>

![案例架构 · 五层、四个资源池](/assets/2026-12-30/ai-platform-case-architecture.png)

### 十个关键决策

每个决策写成「选什么、为什么、放弃了什么、什么时候要重新考虑」。这是架构评审时真正被追问的部分。

**1. 资源暴露方式：DRA 为主。** 理由是推理和训练都需要按 GPU 型号和拓扑选卡，设备插件的 `nvidia.com/gpu: 4` 表达不了这个。放弃的是设备插件的简单性和成熟度。重新考虑的触发点：如果集群只有一种卡型且不需要共享，设备插件足够，DRA 是过度设计。

**2. 共享方式：开发池用 MIG，其他不共享。** 理由是开发作业小而碎，MIG 提供硬隔离，不会互相影响。训练和推理用整卡，避免性能抖动。放弃的是时间片带来的更高密度。重新考虑的触发点：如果开发池利用率长期低于 30%，考虑在 MIG 之上再叠时间片。

**3. 队列系统：Kueue。** 理由是它和 Kubernetes 上游契合度最高，配额、借用、公平共享这套模型够用，而且社区活跃。放弃的是 Volcano 更成熟的 gang 调度和 Volcano 自带的作业管理。重新考虑的触发点：如果要做复杂的作业依赖编排，Volcano 的 vcjob 更合适。

**4. gang 调度：用 Kubernetes 1.38 原生的工作负载感知调度。** 理由是不引入第二个调度器，减少组件。放弃的是 Volcano 和 KAI 更成熟的实现。风险是三个开关都默认关（第 7 章），而且是新功能，字段可能被静默丢弃。重新考虑的触发点：如果遇到原生实现处理不了的场景，换 Volcano，代价是调度器双写的一致性问题。

**5. 多租户边界：命名空间加 ClusterQueue，不做集群级隔离。** 理由是内部团队之间信任度够，多集群的运维成本太高。放弃的是真正的故障隔离。重新考虑的触发点：如果有外部客户或合规要求，推理池要独立集群。

**6. 推理服务编排：LeaderWorkerSet。** 理由是多卡推理需要一组 Pod 一起起一起死，Deployment 做不到。放弃的是 Deployment 的简单性和成熟的滚动升级。

**7. 入口：Gateway API 加推理扩展。** 理由是它能感知 KV 缓存和队列深度来路由，而不是盲轮询。放弃的是传统负载均衡器的运维熟悉度。风险是推理扩展还年轻，端点选择器的实现仓库刚迁移过。

**8. 计量口径：双口径并行。** 推理按 token 计，训练和开发按卡·小时计（第 19 章）。理由是两类负载的成本结构根本不同。放弃的是一套口径的简单性。

**9. 计费形态：先只出账单不收费。** 理由是第 21 章说的，计量准确性要先验证三个月。放弃的是立刻形成成本约束。

**10. 多集群：暂不做。** 理由是一个集群 52 台机器远未到 Kubernetes 的规模上限，多集群会引入调度、镜像、网络三套新问题。重新考虑的触发点：超过 300 台节点，或者需要跨机房容灾。

### 三个容易被忽略的设计点

**镜像分发。** 推理镜像动辄几十 GB，52 台机器同时拉会打满网络。方案是节点本地缓存加预热，新版本上线前先在所有节点预拉。第 15 章提到的 `ImageVolume` 可以把模型权重和镜像分开管理。

**模型权重加载。** 第 2 章算过，140 GB 的权重在 1 GB/s 下要 140 秒。这直接决定了扩容响应速度：如果推理服务扩一个副本要两分半，突发流量根本来不及接。方案是常驻一定冗余副本，而不是靠自动扩容救火。

**升级顺序。** 驱动、Operator、Kubernetes、Kueue、网关，五个东西各有版本节奏。第 24 章的检查单要配一张版本对应表，写清楚谁依赖谁。

**交付物：** 照这个格式写出你们平台的十个关键决策，每个都要有「放弃了什么」和「什么时候重新考虑」。只有「选什么、为什么」的决策文档，评审时经不起问。

## 第 27 章 上线、验收与评审 {#ch27}

**学完能做什么：** 制定一个分阶段的上线计划，定出可验证的验收标准，并撑过一次架构评审。

### 分四期上线

不要一次全上。每期都要有可独立验证的产出，上一期不达标就不进下一期。

<div style="overflow-x:auto" markdown="1">

| 期 | 内容 | 验收标准 |
| --- | --- | --- |
| 一期 | 硬件、驱动、Kubernetes、GPU 可见 | 所有节点 `nvidia-smi` 正常，测试 Pod 能申请到卡，DCGM 指标进了 Prometheus |
| 二期 | 队列、配额、gang 调度 | 256 卡作业能一次起成功；配额超限会排队而不是报错；借用和归还正常 |
| 三期 | 推理服务、网关、路由 | 单节点故障不中断服务；首字延迟 p95 达标；故障切换实测通过 |
| 四期 | 计量、账单、成本看板 | 三个月对账误差在 1% 内；每个团队能看到自己的用量 |

</div>

### 验收标准怎么写

不合格的写法：「平台稳定可用」「调度高效」。无法验证，上线后谁都可以说达标了也可以说没达标。

合格的写法有三个要素：谁来测、怎么测、通过线是多少。例如：

> 平台团队在预发集群连续提交 50 个 8 卡训练作业，其中 20 个超出配额。验收通过的条件是：50 个全部最终成功，无一因 gang 调度半开而死锁；超配额的 20 个全部进入排队状态并在前序作业结束后自动准入；p90 排队时长小于 30 分钟。

### 必须做的三个演练

上线前跑一遍，不要等真实故障来验证：

1. **拔节点。** 在训练作业运行中把一台机器打污点并驱逐，看作业是否从检查点恢复，看多久恢复。
2. **打满队列。** 提交远超配额的作业，确认排队而不是全部失败，确认优先级和抢占按预期工作。
3. **压垮推理。** 把流量加到两倍峰值，看网关是限流还是雪崩，看错误码是否正确（第 18 章）。

### 架构评审的十个问题

评审时大概率会被问到这些。先自己答一遍：

1. 这些卡数是怎么算出来的？单卡吞吐是实测还是估算？
2. 自建和买外部 API 比，每百万 token 成本差多少？差在哪不划算还要自建？
3. 一台机器坏了会怎样？一个机架呢？
4. 最大的训练作业能起来吗？同时起两个呢？
5. 配额超了会发生什么？用户看到什么？
6. A 团队能不能看到 B 团队的数据或作业？
7. 账单错了怎么处理？对账机制是什么？
8. 升级 Kubernetes 要停多久？长作业怎么办？
9. 为什么不用多集群？什么时候要用？
10. 哪些组件是新的、不成熟的？它们出问题的退路是什么？

前八个在第 25、26 章有答案。第 9、10 个在第 26 章的决策表里。如果有问题答不上来，说明设计还有洞。

### 上线后的前三个月

上线不是终点。三件事要在前三个月做完：

- **校准假设。** 第 25 章里的 2000 token/s、70% 利用率、30% 并发系数都是假设，用真实数据替换，重算容量。
- **验证计量。** 第 21 章说的三个月对账期，不收费，只对账。
- **收集实际故障率。** 第 23 章的无故障时间要用你们自己的数据算，检查点间隔按算出来的结果调整。

三个月后重新做一次容量计算。第一次算出来的数几乎总是不准，这不是失误，是因为真实数据还不存在。

**交付物：** 把本章的分期表和十个问题改成你们平台的版本，在立项评审前自己答一遍。

# 第九部分 实验与成长 {#part9}

## 第 28 章 动手实验 {#ch28}

**学完能做什么：** 在一台笔记本或一台云主机上把本书的核心机制跑一遍，其中四个实验完全不需要 GPU。

### 实验清单

<div style="overflow-x:auto" markdown="1">

| 实验 | 需要 GPU | 验证的章节 |
| --- | --- | --- |
| 1. 单机集群和调度基础 | 否 | 第 3、7 章 |
| 2. 队列、配额与借用 | 否 | 第 10、11 章 |
| 3. gang 调度与死锁 | 否 | 第 7 章 |
| 4. 网关路由与故障切换 | 否 | 第 16、17 章 |
| 5. GPU 可见性与 DCGM | 是，1 张 | 第 4、22 章 |
| 6. MIG 切分与回收 | 是，A100/H100 | 第 6 章 |
| 7. DRA 申请与分配 | 是，1 张 | 第 5 章 |
| 8. 推理服务与扩缩容 | 是，1 张 | 第 15 章 |

</div>

前四个用 kind（Kubernetes in Docker）就能做，一台 8 GB 内存的机器够用。建议按顺序做，后面的实验依赖前面建好的集群。

### 实验一：单机集群和调度基础

**目标：** 看懂一个 Pod 从提交到运行中间发生了什么。

建一个三节点的 kind 集群：

```bash
kind create cluster --name lab --config - <<'EOF'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
  - role: worker
  - role: worker
EOF
```

用 `kubectl get events --sort-by=.lastTimestamp -w` 开一个窗口，再在另一个窗口提交一个要求 100 个 CPU 的 Pod。你会看到 `FailedScheduling` 事件，里面写明了每个节点被淘汰的原因。这是第 7 章说的过滤阶段的输出，排障时第一个要看的就是它。

然后把 CPU 要求降到合理值，观察事件序列：Scheduled、Pulling、Pulled、Created、Started。知道这条链在哪一步卡住，就能定位问题在调度、镜像还是运行时。

**检查点：** 你能说出 `FailedScheduling` 和 `Pending` 的区别吗？（前者是调度器已经试过并失败，后者只是还没被调度到。）

### 实验二：队列、配额与借用

**目标：** 亲眼看到配额超限时作业排队而不是报错，以及借用怎么发生。

装 Kueue（版本号用你当前的，这里以 v0.21.2 为例）：

```bash
kubectl apply --server-side -f \
  https://github.com/kubernetes-sigs/kueue/releases/download/v0.21.2/manifests.yaml
kubectl -n kueue-system wait --for=condition=Available deploy/kueue-controller-manager --timeout=300s
```

建两个 ClusterQueue 放进同一个 Cohort，各给 4 个 CPU，都允许借用。然后：

1. 往队列 A 提交 6 个各要 1 CPU 的 Job。前 4 个用自己的配额，后 2 个从 B 借。用 `kubectl get workloads -o wide` 看每个作业的状态。
2. 再往队列 B 提交作业。观察 B 的作业需要等 A 归还借用的资源。归还不是抢回来的，要等 A 的作业自己结束，除非配了抢占。
3. 打开抢占（`reclaimWithinCohort: Any`），重做第 2 步，看 A 借用的作业被驱逐。

**检查点：** 第 2 步里 B 的作业等了多久？这个时间就是第 11 章说的「借用的代价」，它直接决定了你敢不敢开借用。

### 实验三：gang 调度与死锁

**目标：** 制造一次部分调度导致的死锁，再用 gang 调度解决它。

在只有 4 个可用 CPU 的集群上，同时提交两个各要 3 个 Pod、每 Pod 1 CPU 的作业，不开 gang 调度。结果是两个作业各拿到 2 个 Pod，都在等第 3 个，谁也跑不起来，资源全被占住。这就是第 7 章说的死锁。

然后开启 gang 调度重做。如果你的集群是 1.38，试原生的工作负载感知调度（注意第 7 章说的三个开关都要打开）；如果不是，用 Kueue 的 `waitForPodsReady` 或装 Volcano。这次会看到一个作业完整运行，另一个完整排队。

**检查点：** 死锁状态下 `kubectl get pods` 看到的是什么？（全是 Running 和 Pending 混着，没有任何报错。这就是它难排查的原因。）

### 实验四：网关路由与故障切换

**目标：** 验证网关的重试、冷却和降级行为，并看到响应头里的证据。

这个实验本书作者实际跑过，下面是实测结果，你应该能复现出相近的数字。

准备三个假后端，各自实现 OpenAI 兼容的 `/v1/chat/completions`，返回固定文本和 usage 字段，并留一个开关可以让它开始返回 500。然后用 LiteLLM 起一个代理，配两个同名模型指向 pool-a 和 pool-b，再配一个 fallback 模型指向第三个后端，打开重试和冷却。

三轮实测结果：

<div style="overflow-x:auto" markdown="1">

| 场景 | 结果 |
| --- | --- |
| 三个后端都正常，发 40 个请求 | pool-a 20 个，pool-b 20 个，均分 |
| pool-a 全部返回 500，发 40 个请求 | 39 个落到 pool-b，1 个走了 fallback，零错误返回给客户端 |
| a 和 b 都返回 500，发 20 个请求 | 20 个全部走 fallback，响应头 `x-litellm-attempted-fallbacks: 1` |

</div>

实测值，LiteLLM 1.115.1。

值得记住的响应头：

- `x-litellm-model-id`：实际服务的后端，排查「为什么这次慢」的第一个线索。
- `x-litellm-attempted-retries` 和 `x-litellm-attempted-fallbacks`：这次请求重试和降级了几次。
- `x-litellm-response-duration-ms` 和 `x-litellm-overhead-duration-ms`：总耗时和网关自身开销。两者相减就是后端耗时。

第二个场景里那 1 个走 fallback 的请求值得想一想：它发生在 pool-a 刚开始失败、还没被冷却摘掉的窗口里，重试恰好又撞上 pool-a。这就是第 16 章说的冷却窗口，调短了会反复撞，调长了会在后端恢复后仍然不用它。

**检查点：** 把冷却时间改成 1 秒重做场景二，走 fallback 的请求会变多还是变少？为什么？

### 实验五到八：需要 GPU

没有 GPU 的话这四个只能读不能做，但它们是面试和实际工作里最常被问的部分。

**实验五（GPU 可见性）：** 装 GPU Operator，确认 `nvidia-smi` 在 Pod 里能跑，DCGM Exporter 的指标进了 Prometheus。然后跑一个小的矩阵乘法负载，对比设备忙闲和 SM 活跃度这两个数（第 22 章），亲眼看到它们差多少。

**实验六（MIG）：** 用 MIG Manager 把一张 A100 切成不同配置，观察切换过程中卡的可用状态，以及切回整卡需要什么条件。重点体会第 6 章说的「切分不能热改」意味着什么。

**实验七（DRA）：** 装 NVIDIA 的 DRA 驱动，写一个 ResourceClaimTemplate 按属性选卡，提交 Pod，用 `kubectl get resourceclaims` 和 `kubectl describe resourceslice` 看分配过程。

**实验八（推理服务）：** 用 vLLM 或 SGLang 起一个小模型（7B 以下，单卡能装下），用 LeaderWorkerSet 部署，压测看首字延迟和吞吐，再把副本数改成 0 看缩容行为。

### 实验之后

做完这八个，你对本书大部分机制就有了手感。接下来最有价值的事不是做更多实验，而是把你们真实环境里的一个问题拿来，用这些机制解一遍。书里的实验是干净的，真实环境不是，中间的差距就是你要补的东西。

**交付物：** 挑你们环境里一个最近发生过的调度或服务故障，用实验一到四的方法在 kind 上复现它。能复现说明你真的理解了原因。

## 第 29 章 学习路线 {#ch29}

**学完能做什么：** 知道按什么顺序学、每个阶段该做出什么、什么时候可以往下走。

### 四个阶段

这条路线假设你每周能投入 8 到 10 小时。全程大约四到六个月。如果你已经熟悉 Kubernetes，第一阶段可以压缩到两周。

**第一阶段：地基（第 4 到 6 周）**

读第 1 到 6 章，做实验一。

这个阶段的目标不是记住 API，而是建立两个直觉：一是 Kubernetes 的一切都是「声明期望、控制器收敛」，二是 GPU 在 Kubernetes 里不是普通资源，它不可超卖、不可抢占、分配粒度粗。

**做出来的东西：** 一个三节点集群，上面跑着一个你自己写的 Pod，你能讲清楚它从提交到运行的每一步。

**能往下走的标志：** 你能回答「为什么 GPU 不能像 CPU 那样超卖」，而不是只会说「因为显存不够」。

**第二阶段：调度与资源池（第 7 到 12 周）**

读第 7 到 14 章，做实验二和三。

这是本书最核心的部分，也是最容易学浅的部分。衡量标准是你能不能画出一个作业从提交到拿到卡的完整路径，并指出每一步可能卡在哪。

**做出来的东西：** 一套 ClusterQueue 配置，带借用和抢占，你能解释每个数字为什么是这个值。

**能往下走的标志：** 给你一个「作业提交了半小时还没跑」的现象，你能列出至少五个可能原因和对应的排查命令。

**第三阶段：服务与网关（第 13 到 16 周）**

读第 15 到 18 章，做实验四和八。

推理服务和训练作业的关注点完全不同：训练关心吞吐和不被打断，推理关心延迟和不被雪崩。这个阶段要把思维切换过来。

**做出来的东西：** 一个带重试、冷却和降级的网关配置，加上一次故障切换的实测记录。

**能往下走的标志：** 你能说出首字延迟和每字延迟分别受什么影响，以及为什么提高批大小会改善其中一个而恶化另一个。

**第四阶段：运营与设计（第 17 到 24 周）**

读第 19 到 27 章，做第 25 章的容量计算练习。

这个阶段从「让它跑起来」转向「让它可持续」。计量、成本、故障率、升级流程，这些在前三个阶段都是背景，现在变成主题。

**做出来的东西：** 一份你们平台的容量计算和十个关键决策，能拿去评审。

**能往下走的标志：** 你能回答第 27 章那十个评审问题，每个都有数字支撑。

### 三条配套建议

**跟着版本走。** Kubernetes 一年三个版本，GPU 生态变得更快。订阅 Kubernetes 的发布说明和你用的组件的 CHANGELOG，每个版本花半小时扫一遍「Action Required」和「Deprecation」。这半小时能省掉一次故障。

**读源码，但只读关键路径。** 不要通读 kube-scheduler，读它的调度周期主循环；不要通读 Kueue，读它判断一个 Workload 能否准入的那段。读源码的目的是确认文档没说清楚的边界，不是全面掌握。

**找真实问题练手。** 实验环境永远是干净的。真实价值来自「我们集群利用率只有 40%，为什么」这类问题。每解一个这样的问题，学到的比做十个实验多。

### 不建议的学法

- **先背 API 字段。** 字段会变，而且不理解背后的机制时，字段记住了也不会用。
- **跳过没有 GPU 的实验。** 调度、配额、网关这些机制和有没有 GPU 无关，用 kind 就能学透，而且反馈快得多。
- **只学一个调度器。** 至少了解 Kueue 和 Volcano 两套模型的差异，否则在选型时只会说「我们用的是这个」。
- **只读不写。** 每个阶段的「做出来的东西」是必需的，不是可选的。

### 之后往哪走

学完这本书，你大致能独立设计和运维一个几百卡规模的平台。再往上有三个方向：

- **深入推理引擎。** 批处理策略、KV 缓存管理、量化、投机解码。这部分见姊妹手册《LLM 推理专家成长手册》。
- **深入分布式训练。** 并行策略、通信优化、检查点与弹性。这是另一个完整的领域。
- **深入平台规模化。** 多集群、跨区域、万卡级别的网络和存储。这个阶段的问题大多没有现成答案。

**交付物：** 对照四个阶段，标出你现在在哪一阶段，列出这一阶段「做出来的东西」里你还缺的部分。

## 第 30 章 自测题与能力清单 {#ch30}

**怎么用这一章：** 先自己答，答不上来的回到对应章节。答案不在书里逐条列出，但每题都标了出处。

### 基础（第 1 到 6 章）

1. 一个 70B 模型用 BF16 加载需要多少显存？换成 FP8 呢？（第 2 章）
2. 为什么 GPU 不能像 CPU 那样超卖？不可超卖对调度意味着什么？（第 4 章）
3. 设备插件和 DRA 的本质区别是什么？什么情况下设备插件就够了？（第 5 章）
4. MIG、时间片、MPS 三种共享方式，各自的隔离强度和适用场景是什么？（第 6 章）
5. 一张卡切成 MIG 之后要改配置，在线能改吗？（第 6 章）

### 调度与资源池（第 7 到 11 章）

1. 一个 Pod 从提交到绑定节点，调度器做了哪两个大阶段？（第 7 章）
2. 什么是部分调度死锁？没有 gang 调度时它怎么发生？（第 7 章）
3. 把一个大集群分成多个资源池，代价是什么？（第 9 章）
4. ClusterQueue 的 `borrowingLimit` 和 `lendingLimit` 分别限制什么？（第 10 章）
5. 开启借用之后，一个作业最坏要等多久才能拿到自己配额内的资源？（第 11 章）

### 多租户（第 12 到 14 章）

1. 命名空间级隔离和集群级隔离，各自挡得住什么、挡不住什么？（第 12 章）
2. 一个租户的作业能通过哪些途径影响另一个租户？列出至少三条。（第 13 章）
3. 为什么共享 GPU 的租户之间很难做到性能隔离？（第 6、13 章）

### 服务与网关（第 15 到 18 章）

1. 为什么多卡推理服务不能用 Deployment 部署？（第 15 章）
2. 首字延迟和每字延迟分别受什么影响？提高批大小对两者各有什么影响？（第 15 章）
3. 网关的重试、冷却、降级三个机制，各解决什么问题？调错了会怎样？（第 16 章）
4. 429 和 503 对客户端的含义有什么不同？为什么不能混用？（第 18 章）

### 计量与计费（第 19 到 21 章）

1. token 计量和卡·小时计量，各自适用于什么负载？为什么不能统一？（第 19 章）
2. 流式响应的 token 用量从哪里拿？漏了会怎样？（第 19 章）
3. 请求重试时怎么保证不重复计费？（第 19、21 章）
4. 预扣额度和软限额，各自的代价是什么？（第 21 章）

### 运营（第 22 到 24 章）

1. `nvidia-smi` 显示利用率 100%，这说明 GPU 在满负荷工作吗？怎么确认？（第 22 章）
2. 一个 1024 卡的集群，假设单卡平均无故障时间 5 年，每周大约坏几张卡？（第 23 章）
3. 发现一张坏卡后，正确的处理流程是什么？哪一步最容易被省掉？（第 23 章）
4. 升级前要检查哪几类兼容性问题？（第 24 章）

### 设计（第 25 到 27 章）

1. 给定日均 token 量和峰谷比，怎么推出推理需要多少张卡？（第 25 章）
2. 为什么训练池的卡数要按目标利用率反推，而不是直接按卡·小时需求？（第 25 章）
3. 自建平台和买外部 API，成本上怎么比？比的是什么数？（第 20、25 章）
4. 一个架构决策文档，除了「选什么、为什么」，还必须写什么？（第 26 章）
5. 「平台稳定可用」为什么不是合格的验收标准？合格的怎么写？（第 27 章）

### 能力清单

下面这张表可以用来自评，或者用来和团队对齐岗位要求。三个级别大致对应能独立做事、能主导设计、能定方向。

<div style="overflow-x:auto" markdown="1">

| 能力 | 入门 | 胜任 | 精通 |
| --- | --- | --- | --- |
| Kubernetes 基础 | 会用 kubectl 排查 Pod 问题 | 能读懂控制器行为，会写 CRD | 能定位调度器和 API Server 层面的问题 |
| GPU 接入 | 会装 GPU Operator | 能选 DRA 还是设备插件并说清理由 | 能排查驱动、运行时、插件三层的故障 |
| 调度 | 会配 nodeSelector 和亲和性 | 能配 gang 调度和拓扑感知 | 能改调度器插件或写新插件 |
| 资源池与配额 | 会建 ClusterQueue | 能设计借用和抢占策略并验证 | 能权衡隔离与利用率并量化 |
| 多租户 | 会配命名空间隔离 | 能设计租户边界和审计 | 能应对合规要求下的隔离设计 |
| 模型服务 | 会部署一个推理服务 | 能做多卡部署和扩缩容 | 能调优延迟和吞吐的权衡 |
| 网关 | 会配路由 | 能配重试、冷却、降级并实测 | 能设计多池多模型的调度策略 |
| 计量计费 | 懂两种口径 | 能设计数据模型和对账 | 能设计定价策略并与财务对齐 |
| 可观测 | 会看 DCGM 指标 | 能定 SLO 和错误预算 | 能从指标反推系统瓶颈 |
| 整体设计 | 能看懂架构图 | 能独立设计一个平台 | 能主导评审并对决策负责 |

</div>

### 最后

这本书覆盖的是一个完整平台的骨架。真正把你和「读过书的人」区分开的，是你在自己环境里积累的那些书上没有的东西：你们的卡实际能跑多快、你们的作业实际排多久队、你们上次故障的真正原因是什么。

书里每一章末尾的交付物都是在推你去拿这些数字。做完它们，这本书对你的价值才真正兑现。

推理引擎内部的实现细节，本书只讲到够用的程度，想深入看姊妹手册《LLM 推理专家成长手册》。

# 来源与核实 {#sources}

## 核实方式

这本书里的每个版本号、API 字段、命令和数字，都属于下面四类之一。导读里说过这套标记，这里是完整的清单。

**一、核实过的事实。** 版本号、API 字段名、功能门状态、CRD 结构、配置项，都对着一手资料查过：官方发布说明、官方文档的源文件、项目仓库里的 CRD 定义和 CHANGELOG。不是凭印象写的，也不是从二手文章抄的。

**二、计算值。** 书里所有带「计算值」标注的表和数字，都是用给定的公式和假设当场算出来的。公式和假设都写在旁边，你可以用自己的参数重算。显存、加载时间、成本、错误预算、故障概率、容量推导都属于这一类。

**三、实测值。** 只有一处：第 28 章实验四的网关路由和故障切换，用 LiteLLM 1.115.1 加三个自写的假后端真跑过，表里的请求分布和响应头是实际观察到的。第 16 章引用的也是这次实验的结果。

**四、假设值。** 需要你用自己环境的数据替换的，都明确写了「这个数要用你们自己的……替换」。主要是：单卡吞吐 2000 token/s、单卡平均无故障时间 5 年、目标利用率 70%、开发并发系数 30%、GPU 采购价和电价。这些数字只是为了让算例能走通，不代表任何真实环境。

## 没能核实的部分

这一节是这本书和大多数同类材料的区别所在。下面列的都是书里写了、但作者没有亲手验证的东西。你在落地时要自己再确认一遍。

**所有 GPU 相关的命令和配置没有在真实 GPU 上跑过。** 写这本书的环境没有 GPU，也没有可用的 Kubernetes 集群。第 4、5、6 章里的 `nvidia-smi` 输出、MIG 切分命令、DRA 的 ResourceClaim 清单，以及第 22、23 章里的 DCGM 指标名，都来自官方文档和项目仓库里的定义文件，不是运行结果。字段名和命令形式是查过的，但「在你的集群上照抄能不能跑通」没有验证。

**Kubernetes 1.38 的新功能没有在 1.38 集群上验证。** 第 8 章讲的工作负载感知调度、第 5 章讲的 DRA 新特性，都是读发布说明、文档源文件和功能门定义文件得出的。三个开关的名字、默认状态和那条「字段可能被静默丢弃」的警告都查到了出处，但没有实际开启并提交作业验证。这是 1.38 刚发布不久的新功能，实际行为可能和文档有出入。

**第 19 到 21 章的计费代码没有运行过。** 那三章里的 SQL 数据模型、幂等处理、预扣额度的条件更新写法，是根据文档和设计推理写出来的。作者尝试在本地跑一个计费网关的小实验来验证这套逻辑，实验被一次安全检查中断，按既定原则没有绕路重试。所以这部分代码要当作设计草稿看，落地前自己测一遍，尤其是并发下的额度扣减。

**各组件的实际兼容性矩阵没有逐项测试。** 书里提到的版本（Kubernetes 1.38、GPU Operator 26.7.x、Kueue v0.21.2、Gateway API Inference Extension v1.6.2 等）各自的版本号是查过的，但它们两两之间、以及和你的发行版之间能否配合，要你自己在测试集群上验证。第 24 章的升级检查单就是为这件事准备的。

**书里引用的两个安全漏洞没有复现。** 第 4 章提到的容器工具链提权漏洞和第 16 章提到的供应链投毒事件，编号、影响版本和修复版本是查过公告的，但没有复现过。写进来是为了说明「升级不只是功能问题」，不是漏洞分析。

## 来源清单

下面按主题列出书里的主要依据。版本以写作时为准，你读到这里时可能已经有新版本，请以官方最新为准。

**Kubernetes 核心**

- Kubernetes 1.38 官方发布说明，以及 Kubernetes 网站仓库里的文档源文件（调度、DRA、Pod 调度就绪、工作负载感知调度几节）
- Kubernetes 仓库里的功能门定义文件，用来确认每个功能门的阶段、默认值和引入版本
- Kubernetes 1.38 的变更日志，用来确认被移除的 API 和需要操作的升级项

**GPU 接入**

- NVIDIA GPU Operator 26.7.x 的官方发布说明，特别是组件版本对照表
- NVIDIA 设备插件仓库的 README，用来确认时间片和 MPS 的配置格式
- NVIDIA MIG 用户指南里的配置档位表
- NVIDIA DRA 驱动仓库，用来确认 DeviceClass 和 ResourceClaim 的实际字段
- DCGM Exporter 仓库里的默认指标文件，用来确认哪些指标默认开启、哪些要手动打开

**调度与队列**

- Kueue v0.21.2 的官方文档、仓库里的 CRD 定义和 CHANGELOG。CHANGELOG 里那条 `v1beta1` 移除的说明，和那个被删掉的功能门会导致启动失败的提示，都来自这里
- Volcano 和 KAI Scheduler 的仓库，用来确认各自的 API 组和版本
- HAMi 仓库，用来确认共享方案的形态

**服务与网关**

- LeaderWorkerSet 仓库，用来确认多卡推理的编排形态
- Gateway API 和 Gateway API Inference Extension 的 CRD 定义文件，用来确认 InferencePool 的字段和默认值
- Envoy AI Gateway 仓库
- LiteLLM 的官方文档（生产部署和路由两节），以及实际跑起来观察到的响应头

**安全**

- 两个漏洞的官方公告页，用来确认编号、影响版本和修复版本
- Kubernetes 文档里的 Pod 安全标准一节

## 怎么核实这本书

如果你要把这本书当作工作依据，建议这样用：

1. **版本号先对一遍。** 你读到这里时，书里提到的版本可能都已经不是最新的。每个组件去它的官方发布页确认当前版本，以及书里提到的字段有没有变。
2. **计算值用自己的参数重算。** 每个公式旁边都写了假设，把假设换成你们的实测数据，结论可能完全不同。
3. **命令在测试环境跑一遍再上生产。** 尤其是第 5、6 章的 GPU 配置和第 24 章的升级步骤。
4. **第 19 到 21 章的代码自己测。** 这部分没有验证过，而且计费出错的代价很高。

书里任何一处和官方文档冲突的地方，以官方文档为准。
