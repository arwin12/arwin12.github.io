---
layout: post
title: "AI Infra 专家知识体系"
---

从底层硬件、GPU 集群到大模型训练与推理平台

知识地图 · 核心技术清单 · 实战能力 · 学习路线

## 目录

- [文档说明](#sec1)
- [一、AI Infra 技术全景](#sec2)
- [二、12 大知识模块](#modules)
  - [1. AI 基础理论与大模型原理](#mod1)
  - [2. GPU / AI 加速器硬件体系](#mod2)
  - [3. 高性能网络与 GPU 通信](#mod3)
  - [4. AI 服务器与数据中心硬件](#mod4)
  - [5. Linux 操作系统与系统底层](#mod5)
  - [6. AI 训练技术与分布式训练](#mod6)
  - [7. AI 推理架构与推理优化](#mod7)
  - [8. AI 集群管理与 Kubernetes](#mod8)
  - [9. AI 存储与数据基础设施](#mod9)
  - [10. AI Infra 监控、可观测性与性能分析](#mod10)
  - [11. AI Infra 软件生态与开发能力](#mod11)
  - [12. AI 平台工程与商业化运营](#mod12)
- [三、重点技术项目与工具清单](#sec3)
- [四、AI Infra 专家核心实战能力](#sec4)
- [五、从硬件到模型的技术因果关系](#sec5)
- [六、推荐学习优先级与成长路线](#sec6)
- [七、建议长期深入的 8 个研究专题](#sec7)
- [八、建议建立的 AI Infra 知识库目录](#sec8)
- [九、系统级问题分析方法](#sec9)
- [十、结语](#sec10)

## 文档说明 {#sec1}

本文档面向希望系统掌握 AI Infrastructure（AI Infra）的工程师、架构师和技术负责人，覆盖数据中心物理设施、服务器与 GPU、网络通信、操作系统、分布式训练、模型推理、集群调度、监控运维和 AI 云平台。

学习目标不是记住技术名词，而是建立系统级分析能力：理解各层技术依赖关系，能够完成集群部署、性能测试、瓶颈定位、故障排查和平台架构设计。

## 一、AI Infra 技术全景 {#sec2}

<div style="overflow-x:auto" markdown="1">

| 层次 | 主要内容 | 核心目标 |
| --- | --- | --- |
| AI 应用层 | Agent、RAG、多模态、AI Coding、AI 应用 | 定义业务负载与服务体验 |
| 模型层 | LLM、VLM、MoE、Transformer、Embedding | 理解模型结构与计算需求 |
| 计算框架与优化层 | PyTorch、CUDA、NCCL、vLLM、SGLang、Megatron | 提高计算、通信和推理效率 |
| AI Infra 平台层 | Kubernetes、调度、资源管理、多租户、监控、MLOps | 管理和交付 AI 算力服务 |
| 基础设施层 | GPU、CPU、HBM、NVLink、NVSwitch、IB、RoCE | 提供计算、内存和高速互联 |
| 数据中心物理层 | 服务器、机柜、供电、散热、光模块、网络布线 | 保障基础设施稳定运行 |

</div>

## 二、12 大知识模块 {#modules}

### 1. AI 基础理论与大模型原理 {#mod1}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 深度学习基础 | 神经网络、反向传播、梯度下降、Loss Function |
| Transformer | Attention、Self-Attention、Multi-Head Attention、Position Embedding |
| 模型结构 | Encoder、Decoder、Encoder-Decoder |
| 大模型架构 | Dense、MoE、MHA、MQA、GQA |
| 模型精度 | FP32、FP16、BF16、FP8、INT8、INT4 |
| 模型训练 | Pre-training、SFT、RLHF、DPO、GRPO |
| 模型推理 | Prefill、Decode、KV Cache、Token |
| 多模态 | LLM、VLM、Diffusion、音视频生成 |
| 模型压缩与评估 | Quantization、Pruning、Distillation、Benchmark、Perplexity |

</div>

#### 重点理解 / 实战问题

- Transformer 为什么需要 GPU？
- Attention 为什么消耗大量显存？
- MoE 为什么可以降低激活计算量？
- Prefill 和 Decode 为什么具有不同资源需求？
- KV Cache 为什么影响推理并发能力？

### 2. GPU / AI 加速器硬件体系 {#mod2}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| GPU 架构 | SM、CUDA Core、Tensor Core、Warp、Thread |
| GPU 计算 | FP64、FP32、TF32、FP16、BF16、FP8、FP4 |
| GPU 显存 | HBM2e、HBM3、HBM3e、HBM4、显存带宽 |
| GPU 互联 | NVLink、NVSwitch、PCIe、P2P、GPU Direct |
| GPU 内存层次 | Register、Shared Memory、L1、L2、HBM |
| GPU 管理 | MIG、MPS、GPU Partition |
| 监控与故障 | DCGM、NVML、nvidia-smi、XID、ECC、掉卡、降频 |
| 产品生态 | H100、H200、B200、B300、GB200、GB300；AMD Instinct、昇腾等 |

</div>

#### 重点理解 / 实战问题

- 分析 GPU 算力、显存容量、带宽和互联带宽。
- 判断 GPU 更适合训练还是推理。
- 理解故障、降频和拓扑异常对业务性能的影响。

### 3. 高性能网络与 GPU 通信 {#mod3}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 网络基础 | Ethernet、TCP/IP、UDP、RDMA |
| RDMA 技术 | RoCEv2、InfiniBand、iWARP |
| 网卡与交换机 | ConnectX-6 / 7 / 8、BlueField-3、IB Switch、Spectrum-X |
| 高速互联 | 100G、200G、400G、800G、1.6T |
| 网络拓扑 | Fat-Tree、Clos、Rail-Optimized、Dragonfly |
| 数据传输 | GPUDirect RDMA、Zero Copy、DMA |
| 拥塞控制 | ECN、PFC、DCQCN、CNP |
| 通信优化 | Adaptive Routing、SHARP、Multi-Rail |
| 通信软件栈 | NCCL、UCX、MPI、NVSHMEM |

</div>

#### 重点理解 / 实战问题

- RoCE 与 InfiniBand 的区别。
- GPU Direct RDMA 的数据传输过程。
- NCCL Ring、Tree、NVLS 算法。
- AllReduce、AllGather、ReduceScatter、AllToAll。
- GPU 通信中的网络拥塞与性能瓶颈。

### 4. AI 服务器与数据中心硬件 {#mod4}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| CPU 与内存 | x86、ARM、NUMA、PCIe Root Complex、DDR5、MRDIMM、CXL |
| GPU 服务器 | HGX、MGX、DGX、NVL72 |
| PCIe | PCIe Gen4 / Gen5 / Gen6、Lane、Switch |
| 存储 | NVMe、SSD、NVMe-oF |
| 高速连接 | DAC、AOC、光模块、Retimer |
| 机柜 | Rack、Tray、Node、Scale-up |
| 供电 | PSU、PDU、Busbar、48V、HVDC |
| 散热与液冷 | Air Cooling、DLC、CDU、Manifold、Cold Plate、Leak Detection |
| 固件与管理 | BIOS、BMC、CPLD、GPU Firmware、IPMI、Redfish、SEL |

</div>

#### 重点理解 / 实战问题

- GPU 与 CPU 的 PCIe 拓扑关系。
- NUMA 对 GPU 性能的影响。
- GPU 服务器供电与散热设计。
- GB200 / GB300 NVL72 机柜级架构。
- 整机柜交付验收和硬件故障定位。

### 5. Linux 操作系统与系统底层 {#mod5}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| Linux 基础 | Process、Thread、Signal、System Call |
| CPU 管理 | CPU Affinity、NUMA、Cgroup |
| 内存管理 | Virtual Memory、HugePage、OOM |
| 存储管理 | Filesystem、I/O、NVMe |
| 网络管理 | TCP/IP、Routing、Bonding、VLAN |
| 内核与驱动 | Kernel Module、Kernel Panic、NVIDIA Driver、CUDA Driver、OFED |
| 容器与虚拟化 | Docker、Containerd、OCI、KVM、QEMU、SR-IOV |
| 系统调优 | IRQ Affinity、CPU Governor、Sysctl |

</div>

#### 重点理解 / 实战问题

- 常用工具：top、htop、perf、numactl、lscpu、lspci、dmesg、journalctl、iostat、fio、sar。

### 6. AI 训练技术与分布式训练 {#mod6}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 训练基础 | Forward、Backward、Optimizer |
| 并行策略 | DP / DDP、TP、PP、SP、EP、CP |
| 混合并行 | 3D Parallelism、5D Parallelism |
| 分布式框架 | Megatron-LM、DeepSpeed、FSDP |
| 通信优化 | Overlap、Gradient Accumulation |
| 内存优化 | ZeRO、Activation Checkpointing |
| MoE 优化 | Expert Routing、Token Dispatch |
| 训练优化与容错 | FlashAttention、Fused Kernel、Checkpoint、Elastic Training |

</div>

#### 重点理解 / 实战问题

- DP / TP / PP / EP 各自解决什么问题？
- 为什么大模型训练需要多机多卡？
- 为什么 MoE 对 AllToAll 通信有较高要求？
- 计算与通信如何进行 Overlap？
- 如何分析 GPU Utilization 不高的原因？

### 7. AI 推理架构与推理优化 {#mod7}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 推理基础 | Prefill、Decode、Batching |
| 推理引擎 | vLLM、SGLang、TensorRT-LLM、TGI |
| 显存优化 | PagedAttention、KV Cache、KV Cache Offloading |
| 计算优化 | FlashAttention、FlashInfer、Fused Kernel |
| 并行推理 | TP、PP、EP、DP |
| 推理调度 | Continuous Batching、Chunked Prefill |
| PD 分离 | Prefill-Decode Disaggregation |
| KV Cache 管理 | Reuse、Prefix Caching、KV Transfer |
| 量化与解码 | AWQ、GPTQ、FP8、FP4、INT4、Speculative Decoding、EAGLE |
| 服务与指标 | OpenAI API、Streaming、Request Routing、TTFT、TPOT、TPS、Throughput、Concurrency |

</div>

#### 重点理解 / 实战问题

- KV Cache 传输网络与内存管理。
- PD 调度策略与 Prefill / Decode 资源配比。
- 多模型混部与 GPU 利用率优化。
- TTFT、TPOT、吞吐量之间的权衡。

### 8. AI 集群管理与 Kubernetes {#mod8}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 容器编排 | Kubernetes、Docker、Containerd、OCI |
| GPU 调度 | Device Plugin、DRA |
| 资源管理 | GPU Resource、CPU、Memory |
| 集群调度 | Volcano、Kueue、Slurm |
| 调度算法 | Bin Packing、Gang Scheduling |
| 多租户 | Namespace、Quota、RBAC |
| GPU 共享 | MIG、MPS、Time Slicing |
| 网络与存储 | CNI、Multus、SR-IOV、CSI、PV、PVC |
| 集群管理 | Node Lifecycle、Autoscaling、Job、MPI Operator |

</div>

#### 重点理解 / 实战问题

- 部署 GPU Operator。
- 配置 GPU 资源申请、配额和隔离。
- 理解 Gang Scheduling 对分布式训练的作用。

### 9. AI 存储与数据基础设施 {#mod9}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 存储基础 | DAS、NAS、SAN |
| 分布式存储 | Ceph、Lustre、BeeGFS |
| 高性能存储 | GPUDirect Storage、NVMe-oF |
| 对象存储 | S3、MinIO |
| 数据管理 | Dataset、Data Pipeline、DataLoader、Prefetch |
| 数据缓存 | Local Cache、Distributed Cache |
| 向量数据库 | Milvus、Qdrant、Weaviate |
| 数据格式与处理 | Parquet、Arrow、JSONL、Spark、Ray Data |

</div>

#### 重点理解 / 实战问题

- 训练 I/O 如何限制 GPU 利用率？
- GPUDirect Storage 如何减少 CPU 参与？
- 分布式存储如何支撑大规模训练数据？

### 10. AI Infra 监控、可观测性与性能分析 {#mod10}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| GPU 监控 | GPU Utilization、Memory、Power、Temperature |
| GPU 故障 | XID、ECC、掉卡、降频 |
| 网络监控 | Bandwidth、Latency、Packet Loss |
| IB 监控 | Port State、Symbol Error、Link Recovery |
| 系统与集群监控 | CPU、Memory、Disk、I/O、Node、Pod、Job |
| 性能分析 | Nsight Systems、Nsight Compute |
| 网络分析 | NCCL Tests、iperf3、IB Bench |
| 指标与日志 | Prometheus、Grafana、Loki、ELK、Fluent Bit |
| Trace 与告警 | OpenTelemetry、Distributed Tracing、Alertmanager |

</div>

#### 重点理解 / 实战问题

- GPU 利用率低，如何定位？
- NCCL 通信性能下降，如何定位？
- GPU XID 错误如何分析？
- IB 链路异常如何定位？
- 训练性能突然下降，如何找到瓶颈？

### 11. AI Infra 软件生态与开发能力 {#mod11}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| 编程语言 | Python、C++、Bash |
| GPU 编程 | CUDA、Triton |
| 通信库 | NCCL、UCX、MPI |
| 深度学习 | PyTorch、JAX |
| 训练框架 | Megatron、DeepSpeed |
| 推理框架 | vLLM、SGLang、TensorRT-LLM |
| 服务框架 | FastAPI、gRPC、HTTP |
| 集群管理 | Kubernetes、Slurm |
| 自动化与 CI/CD | Ansible、Terraform、Git、GitHub Actions |
| 容器与网关 | Dockerfile、Container Registry、Kong、Envoy、Nginx |

</div>

#### 重点理解 / 实战问题

- 使用 Python 自动化硬件巡检、GPU 测试、NCCL 测试、日志采集和验收报告。

### 12. AI 平台工程与商业化运营 {#mod12}

<div style="overflow-x:auto" markdown="1">

| 知识模块 | 核心知识点 |
| --- | --- |
| AI 云平台 | GPU Cloud、AI Cloud |
| 资源管理 | GPU Pool、Resource Allocation |
| 多租户 | Tenant、Quota、Isolation |
| 模型管理 | Model Registry、Model Serving |
| 模型网关与路由 | LLM Gateway、API Gateway、Model Routing、Fallback |
| 计费系统 | Token Billing、GPU Billing |
| 成本优化 | GPU Utilization、TCO |
| 服务等级 | Availability、Latency、Throughput、SLA |
| 安全 | Authentication、Authorization、Isolation |
| MLOps / LLMOps | Model Lifecycle、Experiment Tracking、Prompt / Model / Inference Monitoring |

</div>

#### 重点理解 / 实战问题

- 设计 GPU 资源池与多租户体系。
- 建立模型路由、计量计费和成本分析机制。
- 设计可用性、延迟、吞吐量等 SLA 指标。

## 三、重点技术项目与工具清单 {#sec3}

<div style="overflow-x:auto" markdown="1">

| 技术方向 | 核心项目 / 工具 | 主要用途 |
| --- | --- | --- |
| GPU 计算 | CUDA、Triton、CUTLASS | GPU 编程、Kernel 优化 |
| GPU 通信 | NCCL、NVSHMEM、UCX | 多 GPU / 多节点通信 |
| 分布式训练 | Megatron-LM、DeepSpeed、FSDP | 大模型训练与并行 |
| 推理引擎 | vLLM、SGLang、TensorRT-LLM | 模型部署与推理优化 |
| Attention 优化 | FlashAttention、FlashInfer | 注意力计算优化 |
| GPU 管理 | DCGM、NVML、GPU Operator | GPU 管理和监控 |
| 集群调度 | Kubernetes、Volcano、Kueue、Slurm | 资源编排与调度 |
| AI 计算平台 | Ray、Kubeflow、KubeRay | 分布式计算与工作流 |
| 高性能存储 | Ceph、Lustre、BeeGFS | 训练数据与模型存储 |
| 监控系统 | Prometheus、Grafana、Loki | 指标、看板与日志 |
| 性能分析 | Nsight Systems、Nsight Compute | GPU 性能剖析 |
| 网络测试 | NCCL Tests、ib\_write\_bw、iperf3 | 通信性能测试 |
| 模型服务 | Triton Inference Server、KServe | 推理服务管理 |
| 模型网关 | LiteLLM、Envoy、Kong | 模型 API 路由与治理 |

</div>

## 四、AI Infra 专家核心实战能力 {#sec4}

<div style="overflow-x:auto" markdown="1">

| 序号 | 实战能力 | 目标水平 |
| --- | --- | --- |
| 1 | GPU 集群部署 | 独立部署多节点 GPU 集群 |
| 2 | GPU 硬件验收 | 完成 GPU、NVLink、NVSwitch 验收 |
| 3 | NCCL 通信优化 | 定位和解决跨节点通信瓶颈 |
| 4 | RDMA 网络优化 | 配置 IB / RoCE 并完成性能调优 |
| 5 | 分布式训练 | 部署多机多卡训练任务 |
| 6 | 推理服务部署 | 部署 vLLM / SGLang 推理集群 |
| 7 | 推理性能优化 | 优化 TTFT、TPOT、TPS |
| 8 | K8s 集群管理 | 构建 GPU 资源调度平台 |
| 9 | 监控与故障诊断 | 建立 GPU 集群可观测体系 |
| 10 | AI Infra 架构设计 | 设计完整的 AI Infra 平台 |

</div>

## 五、从硬件到模型的技术因果关系 {#sec5}

<div style="overflow-x:auto" markdown="1">

| 底层技术 | 直接影响的上层能力 |
| --- | --- |
| GPU 算力、Tensor Core | 模型计算速度 |
| HBM 容量、带宽 | 模型大小、推理吞吐 |
| NVLink、NVSwitch | 单机多 GPU 通信 |
| IB、RoCE | 多机 GPU 通信 |
| NCCL | 分布式训练与推理通信 |
| CUDA、Triton | GPU Kernel 执行效率 |
| Megatron、DeepSpeed | 大规模模型训练 |
| vLLM、SGLang | 大模型推理效率 |
| Kubernetes、Slurm | GPU 资源管理和调度 |
| 存储系统 | 训练数据读取和模型加载 |
| Prometheus、DCGM | 集群监控和性能分析 |

</div>

## 六、推荐学习优先级与成长路线 {#sec6}

<div style="overflow-x:auto" markdown="1">

| 阶段 | 优先级 | 重点内容 | 阶段目标 |
| --- | --- | --- | --- |
| 基础设施底座 | P0 | GPU 架构、服务器、Linux、PCIe、NUMA、IB / RoCE、NVLink | 理解单机和机柜级硬件系统 |
| GPU 集群通信 | P0 | CUDA、NCCL、RDMA、UCX、MPI、网络拓扑、性能测试 | 部署和调优多机多卡通信 |
| 大模型训练 | P0 | Transformer、DP / TP / PP / EP、Megatron、DeepSpeed | 理解并运行分布式训练 |
| 大模型推理 | P0 | vLLM、SGLang、KV Cache、PD 分离、量化、推理优化 | 部署和优化推理服务 |
| 集群与平台 | P1 | Kubernetes、Slurm、GPU 调度、存储、监控、自动化 | 构建可管理的 GPU 集群 |
| AI Infra 架构设计 | P1 | AI Cloud、GPU Pool、资源调度、模型网关、成本优化、SLA | 设计完整的 AI Infra 平台 |

</div>

## 七、建议长期深入的 8 个研究专题 {#sec7}

1. GPU Architecture：从 GPU SM、Tensor Core 到 HBM、NVLink 的底层架构。
1. GPU Communication：NCCL 算法、NVLink、RDMA、SHARP、通信拓扑优化。
1. Distributed Training：大模型分布式训练、混合并行、MoE 通信优化。
1. LLM Inference：vLLM、SGLang、KV Cache、PD 分离和推理调度。
1. GPU Scheduling：Kubernetes、Volcano、Kueue、Slurm 和 GPU 资源池。
1. Inference Optimization：Prefill / Decode 优化、量化、投机解码、Kernel 优化。
1. AI Data Center：GB200 / GB300、NVL72、液冷、800G / 1.6T 网络。
1. AI Cloud Platform：多租户、模型网关、资源计费、GPU 利用率和 TCO。

## 八、建议建立的 AI Infra 知识库目录 {#sec8}

```text
AI-Infra-Knowledge/
├── 01-AI-Basics/
├── 02-GPU-Architecture/
├── 03-Network/
├── 04-Server-DataCenter/
├── 05-Linux-System/
├── 06-Distributed-Training/
├── 07-LLM-Inference/
├── 08-Kubernetes-Scheduling/
├── 09-Storage/
├── 10-Monitoring-Troubleshooting/
├── 11-AI-Software-Ecosystem/
└── 12-AI-Platform-Architecture/
```

## 九、系统级问题分析方法 {#sec9}

AI Infra 专家的核心竞争力，不是掌握多少个工具，而是建立从底层硬件到上层模型的完整因果分析能力。面对集群性能下降、推理吞吐不足或训练任务异常，应从业务负载逐层向下验证，结合指标、日志和基准测试定位瓶颈。

**模型负载 → 推理调度 → GPU Kernel → GPU 利用率 → 显存带宽 → NCCL 通信 → RDMA 网络 → PCIe / NVLink → 服务器硬件**

## 十、结语 {#sec10}

真正的 AI Infra 专家，需要同时具备硬件理解能力、系统工程能力、分布式计算能力、性能优化能力和平台架构能力。建议先夯实 GPU、网络、Linux 和 NCCL 等基础设施底座，再深入分布式训练与推理，最后扩展到集群调度和 AI 云平台。通过持续的部署、测试、调优和故障排查，将知识点转化为可复用的工程方法。
