---
layout: post
title: "AI Infra 专家成长路线与实践方法"
---

从 GPU 集群工程实践走向系统架构与性能专家

## 目录

- [一、目标定位](#sec1)
- [二、选择深度方向：建立 T 型能力](#sec2)
- [三、重点深挖的十个专题](#sec3)
- [四、学习方法：建立闭环](#sec4)
- [五、12 个月成长路线](#sec5)
- [六、实验环境建设](#sec6)
- [七、把现有项目升级为研究型项目](#sec7)
- [八、个人技术知识库建设](#sec8)
- [九、前 30 天行动计划](#sec9)
- [十、衡量成长的标准](#sec10)
- [结语](#sec11)

## 一、目标定位 {#sec1}

AI Infra 专家不只是熟悉某个框架或能够部署 GPU 集群，而是能够从硬件、网络、通信、分布式计算、模型推理、资源调度和平台工程多个层次理解系统，并能定位瓶颈、解释性能差异、设计优化方案，最终支撑稳定且高效的 AI 服务。

建议长期定位：AI Infra System Architect + GPU Performance Expert。

- 解释 GPU、CPU、内存、PCIe、NVLink/NVSwitch、IB/RoCE 网络之间的性能关系。
- 分析 NCCL、分布式训练和推理系统的通信瓶颈，并通过实验验证判断。
- 理解 vLLM、SGLang 等推理引擎的执行流程、调度机制、KV Cache 和并行策略。
- 设计多节点 GPU 集群、Kubernetes GPU 调度、监控告警和故障处理体系。
- 从业务目标出发，完成容量规划、性能评估、架构设计和交付验收。

## 二、选择深度方向：建立 T 型能力 {#sec2}

广度上覆盖 AI Infra 全栈，深度上选择 2–3 个方向形成技术壁垒。

<div style="overflow-x:auto" markdown="1">

| 方向 | 核心内容 | 目标能力 |
| --- | --- | --- |
| GPU Infrastructure | GPU 架构、显存、功耗散热、PCIe、NVLink/NVSwitch、服务器与机柜 | 设计、部署、验收并诊断 GPU 集群 |
| Distributed Computing | NCCL、MPI、集合通信、拓扑、分布式训练与并行策略 | 解释通信性能并定位跨节点瓶颈 |
| LLM Inference | Prefill/Decode、KV Cache、PagedAttention、连续批处理、PD 分离 | 优化吞吐、时延、显存利用率和成本 |
| AI Platform Architecture | Kubernetes、GPU 调度、模型服务、网关、计量计费、可观测性 | 设计企业级 AI 平台整体架构 |
| AI Infra Solution Architecture | 需求分析、容量规划、性能基准、可靠性、交付与成本 | 将技术能力转化为客户解决方案 |

</div>

推荐组合：以 GPU 集群与通信性能为基础，向 LLM 推理优化和 AI 平台架构延伸。

## 三、重点深挖的十个专题 {#sec3}

**GPU Architecture：**SM、CUDA Core、Tensor Core、Warp、寄存器、Shared Memory、HBM、显存带宽、Roofline Model、功耗与时钟。

**NCCL 与 GPU 通信：**Ring/Tree 算法、AllReduce/AllGather/ReduceScatter、通道与协议、拓扑感知、NVLink、PCIe、IB/RoCE、SHARP。

**LLM 推理架构：**模型加载、Tokenizer、Prefill/Decode、Continuous Batching、PagedAttention、Chunked Prefill、调度器与推理引擎执行路径。

**PD 分离与 KV Cache：**Prefill/Decode 分离、KV Cache 生命周期、远程 KV 传输、缓存命中、调度策略及相关系统架构。

**GPU 集群网络：**InfiniBand、RoCEv2、拥塞控制、PFC/ECN、RDMA、Rail 优化、网卡亲和性、网络拓扑与故障诊断。

**分布式训练：**Data/Tensor/Pipeline/Expert Parallelism、ZeRO、梯度同步、Checkpoint、计算通信重叠。

**Kubernetes GPU 调度：**Device Plugin、GPU Operator、节点标签、拓扑感知调度、MIG、配额、Gang Scheduling、多租户隔离。

**性能分析与故障诊断：**Nsight Systems/Compute、DCGM、nvidia-smi、NCCL Tests、XID、日志关联、基线对比和根因分析。

**AI Data Center：**机柜功率密度、供电、液冷、热设计、网络布线、运维、可用性和扩容规划。

**AI Infra 平台架构：**模型网关、API/Key 管理、模型路由、鉴权、限流、计量、成本核算、审计、监控和运营后台。

## 四、学习方法：建立闭环 {#sec4}

1. 原理：弄清楚技术解决什么问题、核心机制是什么、关键指标如何定义。
1. 源码：沿关键调用链阅读源码，关注数据结构、调度逻辑、通信路径和性能决策。
1. 实验：搭建可复现环境，控制变量，记录软硬件版本、拓扑、参数和测试结果。
1. 分析：结合日志、指标、Profile 和理论模型解释结果，区分计算、内存、通信、调度等瓶颈。
1. 输出：形成实验报告、架构图、故障案例、优化建议和可复用脚本，沉淀到知识库。

每个专题至少回答五个问题：解决什么问题？底层如何实现？性能由什么决定？如何测量和定位？生产环境如何部署与运维？

## 五、12 个月成长路线 {#sec5}

<div style="overflow-x:auto" markdown="1">

| 阶段 | 重点主题 | 实践任务 | 阶段交付物 |
| --- | --- | --- | --- |
| 第 1–2 个月 | GPU 架构与服务器 | 梳理 GPU 数据路径；分析功耗、时钟、显存、PCIe/NVLink 拓扑 | GPU 架构笔记、硬件检查脚本、性能基线 |
| 第 3–4 个月 | NCCL 与网络通信 | 单机/多机集合通信测试；改变拓扑、HCA、协议和消息大小做对比 | NCCL 实验矩阵、通信性能分析报告 |
| 第 5–6 个月 | 分布式训练 | 运行多卡训练；比较 DP/TP/PP；观察计算通信重叠与扩展效率 | 分布式训练实验报告 |
| 第 7–8 个月 | LLM 推理优化 | 部署推理引擎；测试并发、输入输出长度、TTFT、TPOT、吞吐和显存 | 推理性能基准与调优报告 |
| 第 9–10 个月 | 集群管理与平台 | 搭建 K8s GPU 集群；实现资源调度、监控、模型服务和网关 | 可演示的 AI Infra 平台原型 |
| 第 11–12 个月 | 系统架构与综合项目 | 完成容量规划、架构设计、压测、故障演练和成本分析 | 完整架构设计文档与综合项目 |

</div>

## 六、实验环境建设 {#sec6}

- 个人开发环境：Linux、Docker/容器、CUDA、PyTorch、Nsight、基础推理框架，用于源码阅读和快速验证。
- 多节点 GPU Lab：至少两台具备 GPU 的服务器并配置高速网络，用于 NCCL、RDMA、分布式训练和推理实验。
- 生产级集群认知：研究机柜级供电散热、交换机拓扑、管理网络、监控、固件版本、升级和故障域。
- 没有真实硬件时可使用云 GPU、开源基准和小规模实验学习机制，但模拟结果不能替代真实集群测量。

## 七、把现有项目升级为研究型项目 {#sec7}

**GPU 集群通信性能模型：**建立单机/跨机 AllReduce、AllGather、ReduceScatter 基线；分析消息大小、算法、协议、HCA、拓扑和并发的影响。

**GPU 集群故障知识库：**整理掉卡、XID、降频、NVLink/NVSwitch 异常、RDMA 错误、NCCL 超时等案例，建立症状—证据—根因—处置流程。

**LLM 推理性能实验室：**对不同模型、并发、输入输出长度、TP 配置和批处理策略测试，建立 TTFT、TPOT、吞吐和成本模型。

**PD 分离验证：**研究 Prefill 与 Decode 分离后的资源利用、KV Cache 传输、网络带宽需求和调度策略，量化收益与代价。

**企业模型服务平台：**构建模型网关、API Key、模型路由、用量统计、限流、成本核算、审计与监控的最小可用原型。

## 八、个人技术知识库建设 {#sec8}

建议建立长期维护的 GitHub 技术知识库，按系统层次组织：

```text
ai-infra-notes/
├── 01-gpu-architecture/
├── 02-server-and-datacenter/
├── 03-linux-and-driver/
├── 04-network-and-rdma/
├── 05-nvlink-nvswitch-nccl/
├── 06-distributed-training/
├── 07-llm-inference/
├── 08-kv-cache-and-disaggregation/
├── 09-kubernetes-and-scheduling/
├── 10-observability-and-troubleshooting/
├── 11-ai-platform/
├── 12-benchmark-and-labs/
└── architecture-and-case-studies/
```

- 每篇文章包含：问题背景、系统原理、架构图、实验环境、操作步骤、关键数据、结果解释、局限性和参考资料。
- 一年沉淀 30–50 篇高质量文章、10 个可复现实验、3–5 个完整架构案例。
- 优先发布有真实数据和可复现步骤的内容，不要只做概念罗列或简单翻译。

## 九、前 30 天行动计划 {#sec9}

1. 第 1 周：建立知识库目录；画出 GPU 节点从模型计算到网络通信的数据路径；整理当前集群拓扑。
1. 第 2 周：选取 NCCL AllReduce/AllGather，建立消息大小、算法/协议、网卡和节点数的实验矩阵。
1. 第 3 周：部署 vLLM 或 SGLang，跑通一个模型，采集 TTFT、TPOT、吞吐、显存占用等指标。
1. 第 4 周：研究 PD 分离与 KV Cache；完成技术报告，明确收益、代价、适用场景和待验证问题。

## 十、衡量成长的标准 {#sec10}

- 初级：能部署组件、执行测试、按手册排障。
- 进阶：能设计测试矩阵、分析性能曲线、定位跨层问题。
- 高级：能阅读关键源码、建立性能模型、提出并验证优化方案。
- 专家：能设计端到端架构，权衡性能、成本、可靠性和可运维性，并将经验沉淀为团队标准。

## 结语 {#sec11}

建议把成长主线聚焦在：GPU Infrastructure → Distributed Computing → LLM Inference → AI Platform Architecture。真正的专家能力，不是记住更多名词，而是面对一套新的 AI 集群时，能够解释它为什么达到当前性能、瓶颈在哪里、如何优化，以及如何把它建设成稳定、可扩展、可运营的 AI 服务平台。
