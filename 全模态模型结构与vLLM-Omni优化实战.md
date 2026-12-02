# 多模态模型架构与推理优化实战

> 从 DeepSeek-V4.1-Flash、Qwen3-Omni-30B-A3B-Instruct 到 MiniMax H3
>
> 内部技术分享｜建议时长：60–75 分钟｜更新日期：2026-12-02
>
> 阅读基础：了解 Transformer、Prefill/Decode 和基本推理部署。本文聚焦推理，不展开训练配方。
>
> 部署示例参考官方 recipe；实验结果可填写在第 10 节。

## 分享导读

这次分享围绕一个问题展开：**当输入从文本扩展到图像、音频和视频，输出从文本扩展到语音与音视频时，推理系统需要怎样变化？**

选择这三个接触过的模型，可以依次建立三种执行模型：

1. **DeepSeek-V4.1-Flash：多模态理解 → 自回归文本输出。** 从熟悉的 LLM 推理出发，讨论 MoE、长上下文和缓存。
2. **Qwen3-Omni：多模态理解 → 文本与流式语音。** 引出 Thinker–Talker、多阶段调度和首音频延迟。
3. **MiniMax H3：多模态条件 → 音视频联合生成。** 扩展到 Diffusion Transformer、VAE、序列并行和媒体交付。

沿着这三个模型，可以把结构差异对应到计算、内存、通信和调度，形成一套从模型结构定位性能瓶颈的方法。

### 目录

- [1. 基本概念与部署入口](#1-基本概念与部署入口)
- [2. 一张图看懂三种执行链路](#2-一张图看懂三种执行链路)
- [3. DeepSeek：从 LLM 推理走向多模态理解](#3-deepseek从-llm-推理走向多模态理解)
- [4. Qwen3-Omni：理解与流式语音协同](#4-qwen3-omni理解与流式语音协同)
- [5. MiniMax H3：音视频联合生成](#5-minimax-h3音视频联合生成)
- [6. vLLM Omni 的系统视角](#6-vllm-omni-的系统视角)
- [7. Qwen3-Omni：从 Thinker 执行优化到多阶段语音流水化](#7-qwen3-omni从-thinker-执行优化到多阶段语音流水化)
- [8. 实战二：DeepSeek 长上下文与 MoE](#8-实战二deepseek-长上下文与-moe)
- [9. 实战三：H3 全链路优化](#9-实战三h3-全链路优化)
- [10. 性能测量、实验记录与排障](#10-性能测量实验记录与排障)
- [11. Ascend 适配时的落地重点](#11-ascend-适配时的落地重点)
- [12. 分享节奏与讨论题](#12-分享节奏与讨论题)
- [附录：术语与官方参考](#附录术语与官方参考)

## 1. 基本概念与部署入口

### 1.1 模型、模态与框架是不同层次

| 名称 | 本文含义 | 应该问的问题 |
|---|---|---|
| LLM | 以语言建模为核心的模型 | Token 如何生成？Prefill 和 Decode 怎样执行？ |
| 多模态理解模型 | 能理解多种输入，输出可能仍是文本 | 图像/音频怎样编码并送入主干？ |
| Omni 模型/系统 | 具备较广的跨模态理解或生成能力，具体能力以模型为准 | 支持哪些输入和输出？是否流式？ |
| vLLM | 推理与服务引擎 | 模型实现、算子、KV 管理、并行和服务如何落地？ |
| vLLM Omni | 面向全模态推理的框架扩展 | 多个生成阶段怎样连接、调度和交付不同模态？ |

理解一个 Omni 模型，可以先看四件事：输入模态、输出模态、流式能力，以及交互方式。

### 1.2 三个模型的能力位置

| 模型 | 主要输入 | 本文关注的输出 | 核心结构 | 分享定位 |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 文本、图像 | 自回归文本 | 视觉编码器 + CED/MoE 主干 | 理解侧、长上下文与缓存 |
| Qwen3-Omni-30B-A3B-Instruct | 文本、图像、音频、视频 | 文本、语音 | 编码器 + Thinker–Talker MoE + Code2Wav | 跨阶段与流式交互 |
| MiniMax H3 | 文本、图像、音频、视频条件，具体组合受任务限制 | 联合生成视频和立体声音频 | 条件编码 + 联合音视频 DiT + 两类 VAE | 生成侧、长序列与媒体链路 |

模型资料：[DeepSeek 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)、[H3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3)。

### 1.3 对应的部署入口

| 对象 | 官方入口 | 部署方式 |
|---|---|---|
| DeepSeek-V4.1-Flash | vLLM recipe；vLLM Ascend 专门教程 | 使用 vLLM 对应的模型实现 |
| Qwen3-Omni Instruct | vLLM Omni 支持表及 Qwen3-Omni recipe | 作为本文多阶段服务演示主线 |
| MiniMax H3 音视频 | vLLM 官方 H3 recipe、H3 系统优化博客 | 已有 Omni 部署入口；按任务、分支和硬件选配 |
| MiniMax H3-Image | Omni 支持表中的单独条目 | 图像生成与编辑，单独配置 |

来源：[Omni 支持表](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/)、[DeepSeek recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)、[H3 recipe](https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3)。具体配置见各模型 recipe。

### 1.4**因果掩码到底在哪里用**

| 模型                    | 模块                     | 是否使用因果限制             | 具体含义                                                 |
| ----------------------- | ------------------------ | ---------------------------- | -------------------------------------------------------- |
| **原版 Transformer**    | Encoder 自注意力         | **否，双向**                 | 输入句子内部可以互相读取                                 |
|                         | Decoder 自注意力         | **是**                       | 只能看已经给出的目标序列前缀                             |
|                         | Decoder 交叉注意力       | **不遮挡未来源位置**         | 可以读取完整 Encoder 输出                                |
| **BERT**                | Encoder 主干             | **否，双向**                 | 每个词可以结合左右上下文                                 |
| **GPT**                 | Decoder 主干             | **是**                       | 每个位置只读取当前及之前的位置                           |
| **DeepSeek-V4.1-Flash** | 前 20 层因果 Encoder     | **是**                       | 历史表示按因果方式形成                                   |
|                         | 后 20 层 Decoder         | **是**                       | 全局 KV 来自前半段，但读取仍遵循因果关系                 |
| **Qwen3-Omni**          | Thinker、Talker 生成主干 | **是**                       | 分别按序生成文本和音频表示                               |
| **MiniMax H3**          | 联合音视频 DiT           | **采用整段 latent 联合迭代** | 生成过程按去噪步骤推进，不按 GPT 的逐 token 因果生成组织 |

## 2. 一张图看懂三种执行链路

先看三个模型的主要数据流：

```mermaid
graph TB
  subgraph D ["DeepSeek-V4.1-Flash：理解与文本生成"]
    D0["文本 / 图像"] --> D1["Tokenizer / Vision Encoder + Projector"]
    D1 --> D2["CED + MoE + 稀疏注意力"]
    D2 --> D3["文本 Token"]
  end
  subgraph Q ["Qwen3-Omni：理解与语音交互"]
    Q0["文本 / 图像 / 音频 / 视频"] --> Q1["Tokenizer / 视觉编码 / AuT"]
    Q1 --> Q2["Thinker MoE"]
    Q2 --> Q3["文本输出"]
    Q2 --> Q4["Talker MoE + MTP"]
    Q4 --> Q5["Code2Wav"]
    Q5 --> Q6["音频块"]
  end
  subgraph H ["MiniMax H3：联合音视频生成"]
    H0["多模态条件"] --> H1["条件编码 / VisualVAE / AudioVAE"]
    H1 --> H2["条件表示 + 噪声 Latent"]
    H2 --> H3["联合音视频 DiT 迭代"]
    H3 --> H4["VisualVAE / AudioVAE 解码"]
    H4 --> H5["媒体编码与 MP4"]
  end
```

DeepSeek 主要沿“编码→主干→文本”前进；Qwen 增加“语音生成→波形”支路；H3 在连续 latent 上反复迭代，再还原和封装媒体。

### 2.1 同样叫生成，执行方式不同

| 维度 | 文本自回归 | Qwen 语音生成 | H3 音视频生成 |
|---|---|---|---|
| 主要生成对象 | 文本 token | 多码本离散音频表示 | 连续音视频 latent |
| 主要循环 | 一轮接一轮 Decode | Codec 时间帧推进，帧内补全码本 | 多次去噪/流匹配采样更新，取决于实现 |
| 历史状态 | 主干 KV、位置等 | Thinker/Talker 状态、声码器左上下文等 | 采样状态、条件、当前 latent 等 |
| 重要交付指标 | 首文本、Token 间隔 | 首可播放音频、播放连续性 | 完整媒体耗时、帧率、音画同步 |
| 优化误区 | 只看平均 TPS | 把文本 TTFT 当首音频 | 把 DiT 单步耗时当请求总耗时 |

批处理、融合、缓存和并行是三类链路共有的优化手段。落地时，重点看各自缓存什么、并行什么，以及最终改善了哪个指标。

## 3. DeepSeek：从 LLM 推理走向多模态理解

### 3.1 结构上要抓住的变化

DeepSeek-V4.1-Flash 原生处理图像和文本，输出仍是自回归文本。视觉编码器和投影层把图像转成主干可处理的表示。[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

其 Causal Encoder-Decoder（CED）采用因果编码器，并从编码器最终隐藏状态构造解码器的全局 KV。模型卡给出的主干为 552B，Prefill/Decode 每 token 激活参数分别为 8B/16B；部署容量还需要计入辅助组件与缓存。[官方技术报告](https://arxiv.org/html/2609.19969v1)

```text
文本 Embedding ───────────────────┐
图像 → DeepSeek-ViT → Projector ──┤
                                 ↓
                      因果 Encoder（20 层）
                                 ↓
                    从最终隐藏状态投影全局 KV
                                 ↓
                         Decoder（20 层）
                                 ↓
                            文本输出

注：这是 CED 的解释图；省略各层具体注意力模式、局部状态和辅助组件。
```
[本图的参考网站](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/deepseek-v4-1-flash.webp)
![alt text](image.png)

### 3.2 缓存结构的变化
| 本层操作 | Full | Reindex | Reuse |
|---|---|---|---|
| 生成本层注意力 **Query** | ✅ | ✅ | ✅ |
| 生成**全局 KV** | ✅ | 复用 | 复用 |
| 生成本层**索引 Query**，重新挑位置 | ✅ | ✅ | 复用位置 |
| 生成本层**局部 SWA KV** | ✅ | ✅ | ✅ |
| 计算本层注意力输出 | ✅ | ✅ | ✅ |
CSA2 通过跨层共享 KV 与索引、复用稀疏选择结果降低成本，并结合 FP4 主 KV。报告给出的 **global KV 占用为 890 bytes/token**；请求还需要局部窗口、索引和运行工作区。此外，SWA Bounded Replay 针对持久化缓存，通过有限窗口重放重建所需状态。[官方技术报告](https://arxiv.org/html/2609.19969v1)

注意：

- **Encoder Full**：从本层输入生成全局 KV。
- **Decoder Full**：从 H₂₀ 生成全局 KV。
- **不分E/D Reindex / Reuse**：沿用已有全局 KV。

DeepSeek-V4.1-Flash 的 CSA2 中，每个 Query 读取最多 **512 个全局条目 + 128 个局部 Token**。

```text
历史：[................................][最近128个Token]
                  ↑                            ↑
         全局选择512个相关条目          局部窗口连续读取
                  └─────────────┬──────────────┘
                          当前层注意力
```

| 部分     | 读取方式                            | 作用                 |
| -------- | ----------------------------------- | -------------------- |
| 全局分支 | 从允许访问的历史中选择 Top-512 条目 | 获取远处的重要信息   |
| 局部 SWA | 连续读取最近 128 个 Token           | 保留附近上下文的细节 |

**512 + 128 = 最多 640 个读取条目。** 全局条目的粒度随模块不同：

- **Encoder**：压缩比例为 2，一个全局条目约由两个 Token 压缩形成。
- **Decoder**：比例为 1，全局条目保持逐 Token 粒度。
- 全局条目与局部窗口可能覆盖相同的原始位置，因此 640 个条目不一定对应 640 个互不重复的 Token。

这让主注意力在长历史中仍保持有限的读取规模；全局索引器负责筛选相关位置，筛选过程也有计算开销。

配置来源：[DeepSeek-V4.1-Flash 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)。   模型还包含 Engram 条件记忆与 DSpark 推测解码，分别带来查表访问和草稿验证等执行环节。[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

### 3.3 CSA2：压缩与稀疏

### 1. 压缩：减少全局 KV 条目数

Encoder 的压缩比例为 2：相邻两个 Token 的表示融合成一个全局 KV 条目。

```text
h₁：[5120]                  h₂：[5120]
    ├─ KV投影 → c₁：[512]       ├─ KV投影 → c₂：[512]
    └─ 门控投影 → s₁：[512]     └─ 门控投影 → s₂：[512]
                    ↓
       每个维度在两个Token之间做Softmax
                    ↓
             按权重逐维融合
                    ↓
                 RMSNorm
                    ↓
           一个全局KV条目：[512]
```

- **KV 投影**：将每个 Token 的特征从 5120 维映射到 512 维。
- **门控融合**：学习两个 Token 在各维度上的贡献。
- **RMSNorm**：稳定融合后的数值尺度，维度保持不变。

例如，2000 个 Token：

```text
[2000, 5120] → 投影 → [2000, 512] → 两两融合 → [1000, 512]
```

缩短的是全局 KV 缓存，主干仍保留 2000 个位置。Decoder 的全局压缩比例为 1，保持逐 Token 条目。

### 2. 稀疏：减少每个 Query 读取的条目数

每个 Query 结合两类信息：

| 分支     | 读取方式                               | 作用               |
| -------- | -------------------------------------- | ------------------ |
| 全局分支 | 索引器从允许访问的历史条目中选 Top-512 | 获取远处的重要信息 |
| 局部 SWA | 连续读取最近 128 个 Token              | 保留附近细节       |

```text
历史全局KV → 索引器打分 → Top-512 ─┐
                                  ├─→ 本层注意力计算
最近128个Token的局部KV ────────────┘
```

以 Encoder 输入 2000 个 Token 为例：

- 全局 KV 压缩为约 1000 个条目。
- 最后一个位置从中选择 512 个全局条目，同时读取最近 128 个局部位置。
- 本次最多读取 640 个条目，汇总成当前位置的一个输出向量。

### 3. 跨层复用：减少重复准备工作

| 模式    | 全局 KV  | 读取位置     |
| ------- | -------- | ------------ |
| Full    | 本层生成 | 本层选择     |
| Reindex | 复用     | 本层重新选择 |
| Reuse   | 复用     | 复用         |

三种模式都使用本层的注意力 Query，并计算本层局部 SWA 和注意力输出。

**压缩让历史少存一些，稀疏让每次少读一些，跨层复用让重复工作少做一些。**

### 3.3 从结构推导优化关注点

可以按工作负载选择 profiling 重点：

- **输入多、输出少：**先观察视觉编码、Prefill 和缓存复用；Decode 优化可能只影响较小一段。
- **输出很长：**观察每步 Decode、专家计算、通信与采样；如果启用推测解码，还要看验收率和额外计算。
- **上下文很长：**分别核算全局 KV、局部窗口、索引、工作区、对齐和碎片。
- **专家分布不均：**看最慢 rank 与 token 路由分布；平均设备利用率可能掩盖等待。
- **使用 Engram 卸载：**同时检查 CPU 内存、NUMA、查表与数据搬运；观察节省 HBM 后的访问延迟变化。

**适合在分享中追问：**如果 Prefill 已明显快于旧结构，但请求 E2E 没有改善，时间是否转移到了排队、视觉编码或通信？

## 4. Qwen3-Omni：理解与流式语音协同

### 4.1 Thinker–Talker 的职责

Qwen3-Omni 的 Thinker 负责理解与文本生成，Talker 负责语音表示生成。两者使用 MoE；音频理解使用 AuT，视觉输入通过视觉编码器处理。Thinker 的文本 token 与多模态条件共同服务语音生成，Talker 可以随文本生成逐步启动语音合成。[官方模型卡](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)

Talker 每个时间步预测主码本，MTP 补全该帧剩余码本，再由因果 ConvNet Code2Wav 合成波形。这里的 MTP 服务于帧内音频码本补全；DeepSeek 的 MTP 则用于草稿生成与验证。[Qwen 技术报告 §2](https://arxiv.org/html/2509.17765v1#S2)

```mermaid
graph LR
  A["音频"] --> B["AuT"]
  C["图像 / 视频帧"] --> D["视觉编码器"]
  E["文本"] --> F["Tokenizer"]
  B --> G["Thinker"]
  D --> G
  F --> G
  G --> H["文本 Token / 对话条件"]
  H --> I["Talker：主码本"]
  I --> J["MTP：残差码本"]
  J --> K["Code2Wav：波形"]
  H --> L["文本客户端"]
  K --> M["音频客户端"]
```

### 4.2 为什么需要时间对齐

音频和视频来自不同采样率，需要按时间戳对齐。Qwen 使用 TM-RoPE 表达时间与空间关系，音视频表示按时间对应；输入处理时必须维护采样与时间戳的一致性。[Qwen 技术报告 §2](https://arxiv.org/html/2509.17765v1#S2)

工程上，可把错误分成两类：

- **表示数量不对：**图像占位符、音频特征长度与模型预期不匹配，通常直接报 shape 或索引错误。
- **数量对、时间错：**请求能够执行，但回答错过关键画面、音画理解偏移。应检查抽帧时间戳、音轨裁剪、重采样和位置编码输入。

### 4.3 资源开销与体验指标

`30B-A3B` 描述 Thinker 的参数规模与激活规模。完整语音服务的资源开销还包括 Talker、编码器和 Code2Wav。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)

客户端体验应该至少区分：

```text
提交请求
  ├─ 预处理 / 编码
  ├─ Thinker 首文本 --------------------------> 文本 TTFT
  └─ Talker 首 Codec → Code2Wav → 传输 / 缓冲 -> 首可播放音频
```

测量时分别记录首文本、首音频块和开始播放的时间，定位用户等待发生在哪一段。[Qwen 技术报告 §2.5](https://arxiv.org/html/2509.17765v1#S2.SS5)

## 5. MiniMax H3：音视频联合生成

### 5.1 从 token 输出切换到 latent 生成

H3 通过对应编码器/VAE 处理不同条件，打包成统一多模态序列，再联合预测音频与视频 latent，最后分别解码。它的生成主干采用 dense 单流 Transformer。[H3 模型卡：架构](https://huggingface.co/MiniMaxAI/MiniMax-H3#model-architecture)

```text
文本 / 视觉语义 → H3-Encoder ─────┐
视觉条件 → H3-VisualVAE ──────────┤
音频条件 → H3-AudioVAE ───────────┤
目标音视频噪声 Latent ────────────┤
                                 ↓
                     Packed Multimodal Sequence
                                 ↓
                    H3-Omni-Transformer 多次迭代
                                 ↓
                Video Latent              Audio Latent
                     ↓                         ↓
              VisualVAE Decoder         AudioVAE Decoder
                     └────────────┬────────────┘
                                  ↓
                      视频编码 + 音频编码 + 封装
                                  ↓
                                MP4
```

### 5.2 三个值得讲清的结构细节

1. **语义表示和重建表示各有作用。** H3-Encoder 使用 Qwen3-VL-32B 权重并取第 50 层隐藏状态；视觉还经过 VisualVAE，音频经过 AudioVAE。
2. **视频被压缩到 latent，再 patchify。** 模型卡的 VisualVAE 压缩为 `f16t4d24`，进入 Transformer 前使用 `1×2×2` patch，因此有效空间降采样为 32 倍。
3. **AdaLN 是推理预计算机会。** 官方给出的 33B Transformer 中约 13B 位于 AdaLN 相关分支；特定推理路径可预计算并缓存 modulation。部署时可以检查这部分预计算是否已生效。

完整服务的显存开销由 Transformer、编码器、VAE 和运行时状态共同组成。[H3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3#h3-base)

### 5.3 用一个数量级估算理解长序列

以 10 秒、24 FPS、1344×768 的视频做数量级估算，暂时忽略边界填充和首帧处理：

```text
视频帧数 ≈ 10 × 24 = 240
视觉 Token 数 ≈ (240 / 4) × (1344 / 32) × (768 / 32)
              ≈ 60 × 42 × 24
              ≈ 60,480
```

实际值还受帧数对齐、padding、条件序列和音频表示影响。这个估算只用于说明：一次 DiT 前向可能就要处理数万视觉 token，而且还会重复多次。

分辨率和时长直接影响序列长度。稠密注意力部分的计算量随序列长度呈平方增长；完整请求还包括线性层、通信和解码，可以分阶段估算开销。

### 5.4 从 Base 到完整 2K 工作流

H3-Context-IR 是托管的预处理与编排系统，不包含在初始开放发布中；H3-Regenerate-2K 使用低分辨率结果与原始上下文做再生成。因此“跑通本地 Base”与“复现完整官方 2K 工作流”是不同验收项。[H3 官方仓库](https://github.com/MiniMax-AI/MiniMax-H3#full-2k-workflow)

原版 H3、FastH3 少步数产物和 H3-Image 也要分别记录模型 revision、任务能力与采样配置。改用蒸馏/LoRA 产物应作为模型或采样方案变化单独评估。

## 6. vLLM Omni 的系统视角

### 6.1 把一个请求看成阶段图

vLLM Omni 将模型执行组织成阶段拓扑。当前文档中，`PipelineConfig` 定义固定拓扑，部署配置控制阶段资源、连接与执行选项；拓扑调整在模型 pipeline 中完成。[Pipeline 与部署配置](https://docs.vllm.ai/projects/vllm-omni/en/latest/configuration/stage_configs/)

```mermaid
graph LR
  A["客户端"] --> B["API / 请求预处理"]
  B --> C["阶段 0：理解 / 编码"]
  C --> D["阶段间传输与缓冲"]
  D --> E["阶段 1：生成"]
  E --> F["阶段 2：波形 / 媒体解码"]
  F --> G["序列化 / 编码 / 返回"]
  G --> A
```

实际部署中，阶段可以合并、分支，也可以使用不同执行引擎。

### 6.2 从单阶段性能转向整条链路

设某阶段 `i` 每秒能处理 `μ_i` 个阶段工作单元，每个请求平均需要 `k_i` 个该单元，则其请求等价容量约为：

$$
\lambda_{\mathrm{capacity},i}\approx\frac{\mu_i}{k_i}
$$

$$
\lambda_{\mathrm{pipeline}}\leq\min_i\left(\frac{\mu_i}{k_i}\right)
$$

若 Talker 持续比 Thinker 慢，下游队列会增长；继续放大 Thinker 并发可能增加内存占用和尾延迟。调优目标应是**满足质量和延迟约束下的最大稳定吞吐**。

### 6.3 三类缓存

| 缓存 | 缓存对象 | 复用条件举例 | 关注点 |
|---|---|---|---|
| 自回归 KV / Prefix Cache | 处理过的序列状态 | 前缀、位置、模型与处理语义一致 | 多模态身份及配置是否进入缓存键 |
| 多模态编码缓存 | 图像/音频等编码结果 | 相同内容与确定的预处理/编码器 | 裁剪、采样率、抽帧配置变化 |
| Diffusion 中间结果复用 | 步间特征等 | 所选方法适用且误差可接受 | 可能改变轨迹和生成质量 |

调优时同时观察命中率、缓存容量和淘汰频率，并对照命中前后的输出。

## 7. Qwen3-Omni：从 Thinker 执行优化到多阶段语音流水化

![image-20261201195054329](https://cdn.jsdelivr.net/gh/yzlbig/Picture-bed@img/img202612011950881.png)

Qwen3-Omni 的推理优化可以沿两层展开：先优化 Thinker 的执行，再优化完整语音链路的阶段协同。

| 路线 | 模型与执行链路 | 框架 | 优化重点 |
|---|---|---|---|
| 昇腾理解与推理 | Thinking：多模态输入 → Thinker → 文本 | vLLM + vllm-ascend | 量化、TP/EP、图执行、异步调度 |
| 多模态语音交互 | Instruct：Thinker → Talker → Code2Wav → 文本与语音 | vLLM Omni | 分阶段批处理、分块传递、异步输出、阶段扩容 |

本节对应两份官方资料：[Ascend Thinking 部署与调优教程（v0.23.0）](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3-Omni-30B-A3B-Thinking.html)、[vLLM Omni 多阶段优化实战](https://vllm.ai/blog/2026-07-01-qwen3-omni-optimization)。前者是 NPU 理解侧部署，后者是 GPU 语音链路优化；实验数据分别记录平台、版本和负载。

### 7.1 先看结构：单阶段与多阶段的差别

```text
Thinking：
图像 / 音频 / 视频 / 文本 → 输入编码 → Thinker → 推理过程与文本回答

Instruct 完整语音链路：
多模态输入 → Thinker → 文本输出
                 └─→ Talker → 音频码本 → Code2Wav → 波形音频
```

Thinking 教程聚焦 Thinker 组件。完整语音链路则增加了两个不同类型的工作：Talker 按步生成音频表示，Code2Wav 将音频表示转换成波形。除了模块本身的执行耗时，还要考虑阶段间的数据交接和排队。

### 7.2 Ascend：把 Thinker 的执行做快

以下是 Ascend v0.23.0 教程中的主要配置与调优方向。

| 优化项 | 教程中的做法 | 为什么有用 |
|---|---|---|
| 混合 W8A8 | Attention 投影采用静态 W8A8；MoE 专家采用动态 W8A8；Embedding、Q/K Norm、路由 gate 保留 BF16 | 降低权重存储与计算开销，关键环节保留精度 |
| TP / EP | 低延迟示例采用 TP4，并启用专家并行 | 分摊计算与专家权重，同时引入通信，需要结合负载取舍 |
| 图执行 | `FULL_DECODE_ONLY` | 对 Decode 执行图进行重放，减少反复下发算子的开销 |
| 异步调度 | `--async-scheduling` | 减少调度与模型执行之间的等待 |
| 批处理预算 | 调整 `max_num_seqs`、`max_num_batched_tokens` | 平衡吞吐、排队延迟和运行内存 |
| 长上下文 | YaRN、增大长度上限、降低并发上限 | 为更长输入及其 KV 缓存安排资源 |

注意这里的两个“异步”含义不同：**异步调度处理引擎内部的调度与执行；后文 Async Chunk 处理多个模型阶段的数据交接。**

教程给出的三类场景如下：

| 场景 | 典型配置 | 调优思路 |
|---|---|---|
| 高吞吐 | W8A8、TP1 | 降低单实例资源占用，为并发服务留出空间 |
| 低延迟 | W8A8、TP4、EP | 使用更多计算资源降低单请求生成延迟 |
| 长上下文 | W8A8、TP4、EP、YaRN；并发上限由 100 调整到 14 | 用并发容量换取更长的上下文 |

A3 的一张 NPU 包含两个 die，TP4 在该教程中对应四个芯片、两张 NPU。部署参数中的设备数量应按芯片编号理解。

来源：[教程 §3 量化说明、§5 部署、§9 性能调优](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3-Omni-30B-A3B-Thinking.html)。该页部分评测示例引用 v0.13.0rc1，适合说明测量流程；本节不将其作为上述配置的 A/B 收益。

#### 7.2.1 从 RoPE 到 YaRN：长上下文怎样扩展

**RoPE 用旋转表示位置；YaRN 调整旋转频率和注意力强度，让模型适应更长上下文。**

**① RoPE：把位置变成旋转角度。** 将 Q、K 向量每两个维度分成一组。第 $j$ 组在位置 $p$ 的旋转矩阵为：

$$
R(p\theta_j)=
\begin{bmatrix}
\cos(p\theta_j)&-\sin(p\theta_j)\\
\sin(p\theta_j)&\cos(p\theta_j)
\end{bmatrix},
\qquad
\theta_j=b^{-2j/d}
$$

$b$ 是频率基数，$d$ 是旋转维度数。完整矩阵由各组二维旋转矩阵组成：

$$
R_p=\operatorname{diag}\bigl(R(p\theta_0),R(p\theta_1),\ldots\bigr)
$$

旋转后的 Q、K 及其点积为：

$$
\widetilde Q_p=R_pQ_p,\qquad
\widetilde K_q=R_qK_q
$$

$$
\widetilde Q_p^\top\widetilde K_q
=Q_p^\top R_{q-p}K_q
$$

因此，**注意力分数同时受到内容和相对距离 $q-p$ 的影响**。高频组转得快，提供精细的局部位置线索；低频组转得慢，提供较大尺度的位置线索。

**② PI：统一放慢旋转。** 上下文从 $L$ 扩展到 $L'$，扩展倍数为 $s=L'/L$。PI 将所有频率除以 $s$：

$$
\theta'_j=\frac{\theta_j}{s}
$$

这样把更长的位置范围映射进原范围，但相邻 Token 的角度差也缩小，可能削弱局部位置分辨能力。

**③ NTK-aware → NTK-by-parts：区别对待不同频率。** NTK-aware 通过调整基数 $b$，让高频少变、低频多变；NTK-by-parts 则明确分段：

| 频率 | 处理 | 目的 |
|---|---|---|
| 高频 | 保持原频率 | 保留局部细节 |
| 中频 | 平滑混合 | 连接两种尺度 |
| 低频 | 频率除以 $s$ | 扩展长距离范围 |

先计算波长、原上下文内的旋转圈数，再得到混合权重：

$$
\lambda_j=\frac{2\pi}{\theta_j},\qquad
r_j=\frac{L}{\lambda_j},\qquad
\gamma_j=\operatorname{clip}\left(\frac{r_j-\alpha}{\beta-\alpha},0,1\right)
$$

$$
\boxed{\theta'_j=\gamma_j\theta_j+(1-\gamma_j)\frac{\theta_j}{s}}
$$

$\alpha,\beta$ 控制分段边界；$\gamma_j=1$ 保留原频率，$\gamma_j=0$ 完全插值。**局部刻度尽量保持，长距离刻度进行拉伸。**

**④ Attention Scaling：校准注意力强度。** 使用新频率旋转 Q、K 后，调整 softmax 前的分数：

$$
\operatorname{Attention}
=\operatorname{softmax}\left(
\frac{\widetilde Q\widetilde K^\top}{t\sqrt{d_k}}
\right)V
$$

$t<1$ 时分布更集中，$t>1$ 时更平缓。也可同时将 Q、K 乘以 $1/\sqrt t$，实现等价缩放。YaRN 论文对 LLaMA 系列给出的经验值为：

$$
\frac{1}{\sqrt t}=1+0.1\ln s
$$

例如扩展 8 倍时，$t\approx0.685$，注意力分数约放大 1.46 倍。

**⑤ YaRN：两部分组合。**

$$
\boxed{\text{YaRN}=\text{NTK-by-parts}+\text{Attention Scaling}}
$$

工程流程：**配置扩展倍数 → 计算新频率与 sin/cos → 旋转并缩放 Q、K → 正常计算 Attention**。Dynamic Scaling 则随当前长度调整扩展倍数，需要同步处理位置缓存与 KV Cache。

vLLM 在启动时通过 `--hf-overrides` 配置 YaRN，并用 `--max-model-len` 设置服务长度上限。上表中的长上下文配置还降低了并发，为更长请求的 KV Cache 腾出空间。**YaRN 扩展位置表示能力，降低并发解决内存容量问题。** 长上下文效果结合微调与实际任务评测确认。

参考：[YaRN 论文 §2–§3](https://arxiv.org/html/2309.00071v2)、[vLLM 上下文扩展配置](https://docs.vllm.ai/en/v0.33.0/features/context_extension/)。

### 7.3 vLLM Omni：先把三个阶段分别调度和合批

```text
Stage 0：Thinker   —— 理解输入、生成文本
Stage 1：Talker    —— 生成音频码本
Stage 2：Code2Wav  —— 将码本解码成波形
```

三个阶段的计算特点不同：Thinker 是语言模型生成，Talker 包含短小且反复执行的码本预测，Code2Wav 处理音频块。分阶段以后，可以分别设置批大小、并发上限、图执行方式和设备布局。

**批处理的作用：**将多个请求的 Talker 预测或 Code2Wav 解码合并执行，让设备一次处理更多工作，摊薄小任务的固定开销。注意：vLLM Omni 各阶段独立调度与合批；Thinker、Talker 等自回归阶段采用连续批处理，Code2Wav 按音频块合批。

图执行也按阶段安排。官方 CUDA 实战中，Thinker 与 Talker 使用外层 Decode 图；Talker 内部 code predictor 结合 `torch.compile`；Code2Wav 使用针对波形解码的内部图。它们优化的是不同执行边界。

### 7.4 Async Chunk：上游产出一块，下游就处理一块

完整输出交接会造成阶段等待：

```text
Thinker 完成 → Talker 完成 → Code2Wav → 音频返回
```

Async Chunk 将数据交接改成分块，让阶段重叠执行：

```text
Thinker：   生成第1块 → 生成第2块 → 生成第3块
Talker：         处理第1块 → 处理第2块 → …
Code2Wav：             解码第1块 → 解码第2块 → …
客户端：                     收到首段音频 → 持续接收
```

- Thinker → Talker：按 Decode 步传递增量结果。
- Talker → Code2Wav：累积一定数量的 Codec 帧后传递。
- Code2Wav：逐块解码并输出音频。

**核心收益是让用户更早听到第一段声音。** 完整请求耗时、吞吐和首音频延迟分别测量。

官方 Async Chunk 文档给出的 H800 实验：随机文本输入 100 Token、文本输出 100 Token 并生成音频，单并发、Code2Wav batch size 为 1、开启图执行：

| 指标 | 关闭 Async Chunk | 开启 Async Chunk |
|---|---:|---:|
| 平均首音频延迟 TTFP | 6459.34 ms | 522.99 ms |
| 平均完整请求耗时 E2E | 6581.80 ms | 6179.79 ms |

这组数据说明：首音频等待大幅缩短，完整生成耗时小幅下降。[官方 Async Chunk 设计与测试](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/async_chunk/)

### 7.5 Async Output：整理上一块输出时，继续算下一步

分块已经让下游更早开工，但上游每一步仍要处理张量拷贝、切片和输出对象构造。如果这些操作同步执行，会推迟下一步 Decode。

```text
同步输出：
第N步计算 → 拷贝 / 整理输出 → 第N+1步计算

异步输出：
计算路径：第N步计算 → 第N+1步计算
输出路径：      第N步输出拷贝 / 整理 / 交付
```

**Async Chunk 解决阶段之间的整段等待；Async Output 解决输出处理阻塞下一步计算。** 输出缓冲要保留到消费完成，避免下一轮执行覆盖仍在传输的数据。

机制参考：[异步输出设计（v0.32.0）](https://docs.vllm.ai/projects/vllm-omni/en/v0.32.0/design/feature/omni_async_output_materialization/)。当前 Model Runner V2 通过原生输出 worker 管理快照和交付，具体实现见[当前异步输出文档](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/omni_async_output_materialization/)。

### 7.6 官方实战：逐项叠加后的效果

官方多阶段优化文章采用 Qwen3-Omni-30B-A3B-Instruct、Seed-TTS 英文负载，测试并发 1/16/32/64，每组预热 5 次。下面列出并发 64、640 个请求的结果：

| 累计配置 | 吞吐 req/s | 平均首音频延迟 TTFP | 平均音频 RTF |
|---|---:|---:|---:|
| 分阶段 + Batch | 2.2 | 5884 ms | 1.15 |
| 加 CUDA Graph | 8.6 | 2790 ms | 0.59 |
| 加 Async Chunk | 9.3 | 655 ms | 0.63 |
| 加 Async Output | 11.3 | 631 ms | 0.47 |
| 增加语音阶段副本 | 11.7 | 632 ms | 0.47 |

前四行将 Thinker、Talker、Code2Wav 分别放在三个可见 GPU 上，各一个副本；最后一行在相同三个 GPU 的布局下保留一个 Thinker，将 Talker 和 Code2Wav 各扩展为两个副本。

这组实验里，**图执行主要提高吞吐，分块主要降低首音频等待，异步输出进一步提高吞吐**。副本扩容的额外收益较小，需要先确认对应阶段确实在排队。Async Chunk 后 RTF 从 0.59 到 0.63，也说明首音频和整体效率要一起观察。

数据来源：[vLLM 官方 Qwen3-Omni 多阶段优化实战](https://vllm.ai/blog/2026-07-01-qwen3-omni-optimization)。以上为该次 GPU 实验，Ascend 侧通过自己的环境和负载建立对照结果。

### 7.7 部署入口：两条路线分别启动

**路线 A：Ascend Thinking。** 按 v0.23.0 教程选择 BF16/W8A8、TP 和 EP 配置，使用普通 `vllm serve`。其配置骨架如下：

```text
vllm serve <Thinking模型路径>
  --tensor-parallel-size <所选TP规模>
  --async-scheduling
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

这是参数结构示意；完整启动命令使用[Ascend 教程 §5 / §9](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3-Omni-30B-A3B-Thinking.html)。W8A8 使用 `--quantization ascend`；BF16 去掉该参数。多卡 EP 按所选配置启用。

**路线 B：Instruct 完整语音链路。** 在配套的 vLLM Omni 环境启动：

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

文本与语音输出检查：

```bash
curl --fail-with-body http://localhost:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "messages": [{"role": "user", "content": "请用两句话介绍全模态模型。"}],
    "modalities": ["text", "audio"]
  }'
```

逐阶段并发可以单独覆盖，下面数值用于开始实验：

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
  --stage-overrides '{"0":{"max_num_seqs":8},"1":{"max_num_seqs":4},"2":{"max_num_seqs":4}}'
```

启动与请求参考 [Qwen3-Omni recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen3-Omni.md)。本文使用 Chat Completions 链路讲解分块；该 recipe 的 `/v1/realtime` 示例采用关闭 async chunk 的单独配置。

### 7.8 内部实验：先测执行，再测流水

| 组别 | 对照变量 | 重点指标 |
|---|---|---|
| Thinker 执行 | BF16 / W8A8 | 精度、内存、TTFT、TPOT、吞吐 |
| Thinker 执行 | TP规模 / EP配置 | 单请求延迟、通信耗时、单位设备吞吐 |
| Thinker 执行 | eager / 图执行 | 预热与捕获成本、热态生成延迟 |
| 完整语音链路 | 文本 / 文本+语音 | 新增阶段耗时与资源开销 |
| 完整语音链路 | Async Chunk off / on | 首音频延迟、E2E、RTF、音频连续性 |
| 完整语音链路 | 阶段批大小 / 副本数 | 排队、吞吐、首音频 P95、设备占用 |

每组固定模型 revision、软件版本、输入素材、输出预算与预热方式。GPU 和 NPU 各自保存结果；Thinker 侧记录文本与推理质量，语音链路增加试听、截断和播放连续性检查。

分享时按这条线展开即可：**模块内先减少计算与下发开销，模块之间再减少交接等待，最后按瓶颈配置批处理与副本。**

## 8. 实战二：DeepSeek 长上下文与 MoE

### 8.1 从专门 recipe 建立基线

使用 [DeepSeek-V4.1-Flash vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) 选择实际硬件、并行策略和权重变体，再保存生成的命令。页面默认模型可能指向 `-1017` 更新，复现最初版本时必须显式锁定模型和 revision。

启动入口：

```text
vllm serve <锁定版本的 DeepSeek-V4.1-Flash 权重> <匹配硬件的 recipe 参数>
```

先以较短上下文和低并发验证文本与图像请求，再向业务长度扩展。训练支持的最大上下文、引擎设置上限、硬件容量和满足 SLA 的业务长度是四个不同边界。

### 8.2 四个对照实验

| 实验 | 控制与变量 | 应保留的观测 | 常见错误解读 |
|---|---|---|---|
| D1：输入长度 | 固定短输出；逐级增加输入 | Prefill、TTFT、内存各项 | 把一切增长归因于 KV |
| D2：前缀复用 | 复用前缀 vs 唯一前缀，保持长度分布相近 | 命中率、Prefill、缓存占用、质量 | 用刻意高命中负载代表线上 |
| D3：并行策略 | 固定硬件与负载，比较受支持的 TP/EP 组合 | 最慢 rank、collective 时间、吞吐 | 仅凭平均利用率判断负载均衡 |
| D4：推测解码 | 同一目标模型，开启/关闭受支持实现 | 验收率、有效 tokens/s、额外内存 | 认为“猜得多”必然更快 |

**D2 的正确性检查：**更换图片内容、处理配置或位置条件时，确认不会错误命中；相同输入命中与未命中时比较任务结果。

**D4 的收益分解：**一次草稿与验证的成本，必须低于生成相同数量有效 token 的基线成本。高并发时资源争用可能改变单请求低并发下的结论。

### 8.3 什么时候考虑 PD 分离

Prefill/Decode 分离适用于两类工作对资源的要求明显不同，且请求规模能够利用独立资源池的情况。必须同时计入 KV/状态传输、跨池排队和路由开销。

CED、跨层缓存共享和局部重放让缓存传输更依赖模型实现。KV connector 需要处理这些模型状态。 在目标后端先验证多轮、命中/未命中、取消与重试，再做容量对比。

Ascend 有单独的 [DeepSeek-V4.1-Flash 部署教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)，应按其中模型特定配置执行。

## 9. 实战三：H3 全链路优化

### 9.1 先确定测的是哪条链路

```text
端到端耗时 = 入口与排队
           + 条件准备/编码
           + 采样循环
           + 视频/音频 VAE 解码
           + 数据搬运
           + 媒体编码/封装
           + 响应交付
```

有异步重叠时，沿时间线的关键路径计算 E2E。阶段拆分用于归因，客户端测量用于验收。

### 9.2 官方案例：系统优化与少步数优化分开看

vLLM 官方 H3 文章给出了一个可用于分享的公开案例：8×B300、1344×768、24 FPS、同一原版模型和采样条件下，完整 MP4 客户端耗时从 Diffusers 的 **82.239 秒**降至 vLLM Omni 的 **56.917 秒**，约 **1.445×**。该口径包含完整文件返回，排除加载和预热。[官方 H3 系统优化文章](https://vllm.ai/blog/2026-09-01-minimax-h3-production-serving)

文章同时展示 FastH3 少步数路径，但由于产物与实验条件不同，明确不把它和原版基线直接相除来报告收益。实验可以分两组：一组比较相同模型的系统实现，一组比较不同模型或采样方案的质量与延迟。

### 9.3 从最贵的阶段开始

| 阶段 | 待验证的优化动作 | 所需证据 | 可能的代价 |
|---|---|---|---|
| 编码 | 去除重复编码；合适的驻留/分置 | 编码耗时和加载/搬运记录 | 占用显存或增加传输 |
| DiT 算子 | 融合小算子，减少中间张量 | launch、HBM 流量与 kernel 时间 | 数值差异、后端约束 |
| 注意力/通信 | 合适的注意力后端、序列并行布局 | 注意力与 collective 时间线 | 跨卡通信和 padding |
| VAE | tiling、受支持的并行解码 | 峰值内存、解码时间、输出质量 | 接缝、重叠计算或通信 |
| 媒体返回 | 减少重复格式转换和 CPU 拷贝 | D2H、IPC、编码与封装耗时 | 更复杂的缓冲管理 |
| 近似生成 | 经适配的少步数、缓存或稀疏方案 | 端到端收益与质量回归 | 轨迹和质量变化 |

### 9.4 启动入口和工作负载

[H3 官方 recipe](https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3) 可以按硬件生成 Omni 命令。其任务包括 `T2VA`、首末帧条件 `FL2VA` 和多参考 `Ref2VA`；本地目录和所加载分区会影响服务能力。准备模型时保留目录结构，保证媒体处理工具可用，并锁定原版或衍生产物。

本次内部复现建议先做 **T2VA、768p、固定时长、固定种子、单并发**；任务、分辨率是否被所选权重支持，以实际 recipe 为准。第一轮只比较相同权重与相同采样条件下的实现变化。

| 实验 | 主要变量 | 保持不变 | 验收重点 |
|---|---|---|---|
| H1 | 受支持的序列并行规模 | 权重、采样、输出 shape | DiT 总耗时、最慢 rank、通信 |
| H2 | VAE tile/并行方式 | DiT 配置、同一 latent 或等价固定输入 | 解码峰值、接缝与音画质量 |
| H3 | 媒体搬运/封装实现 | 相同解码输出 | 文件交付时间、帧数、音轨 |
| H4 | 原版 vs 少步数产物 | 尽量匹配任务与素材集 | 质量—延迟曲线，单独列为模型方案实验 |

需要补充长时长、复杂运动、多人对话、文字细节和多参考素材。用这些场景观察少步数方案的质量变化。

### 9.5 Amdahl 定律：为什么 DiT 优化后还得看 VAE

举个例子：假设原请求中 DiT 占 80%，其他部分占 20%。即使 DiT 加速 4 倍：

```text
整体加速比 = 1 / (0.8 / 4 + 0.2) = 2.5
```

此时其他部分已占新总时长的一半。这时重新采样性能时间线，把优化重点转向 VAE、搬运或媒体编码。

### 9.6 媒体有效性检查

可在生成后的本地文件执行：

```bash
ffprobe -v error -show_entries \
  stream=index,codec_name,codec_type,width,height,r_frame_rate,duration,sample_rate,channels \
  -of json output.mp4
```

还要检查文件可解码、预期帧数/时长、非黑帧、音频非全静音、音画同步与任务遵循。元数据正确只是第一步；内容质量需抽样观看和试听。

“生成耗时小于播放时长”是完整文件的实时因子口径；“边生成边播放”还要求首帧、分块交付和播放缓冲设计。两者分别验收。

## 10. 性能测量、实验记录与排障

### 10.1 统一指标，但保留不同模态的定义

| 指标 | 建议定义 | 适用范围 |
|---|---|---|
| 文本 TTFT | 客户端提交到首个非空可见文本内容 | 文本输出；思考内容与正文需注明 |
| TPOT | `(末 token 时间 − 首 token 时间) / (输出 token 数 − 1)` | 至少 2 个 token；流式 chunk 需区分 |
| ITL | 相邻 token 到达间隔 | 一块含多个 token 时不能直接用 SSE 块间隔替代 |
| 首音频块延迟 | 提交到首个非空有效音频块到达 | 流式语音 |
| 首可播放延迟 | 提交到达到播放缓冲条件 | 语音交互，包含客户端缓冲 |
| 音频 RTF | 合成耗时 / 有效音频时长 | 注明含不含首包等待与网络 |
| 视频 RTF | 完整生成/交付耗时 / 有效媒体时长 | 注明是服务端还是客户端口径 |
| Goodput | 同时满足质量与 SLA 的成功请求数 / 时间 | 线上容量评估 |
| 峰值内存 | 明确设备、统计范围和观测方式 | 所有模型 |

同时保留 P50/P95/P99、错误率、输入/输出分布和样本数。少量样本可以演示流程，但不足以给出可信的 P99。

### 10.2 让阶段日志可以解释端到端延迟

可以用下面的埋点结构关联同一请求的关键事件：

```json
{
  "request_id": "demo-001",
  "experiment_id": "qwen3-omni-baseline-001",
  "workload_bucket": "audio_15s",
  "status": "ok",
  "client_submit_ms": 0,
  "client_first_text_ms": null,
  "client_first_audio_chunk_ms": null,
  "client_playable_ms": null,
  "client_done_ms": null,
  "stage_observations": [],
  "quality_pass": null
}
```

客户端事件使用同一单调时钟的相对值。跨进程/跨节点事件用 trace 关联，各阶段尽量在自身时钟内计算 duration；时钟未校准时不要直接相减。GPU/NPU 异步执行还要区分主机入队时间与设备完成时间。

### 10.3 对照实验流程

1. **锁定基线。** 保存权重 revision、镜像 digest、源码 SHA、启动命令、任务集和质量标准。
2. **确认正确。** 验证真实业务输入、输出模态和媒体结果，再进入压测。
3. **建立负载。** 按输入模态、长度、输出预算分桶；区分固定并发测试与固定到达率测试。
4. **做消融。** 一次改变一个主要变量；先独立测收益，再测组合配置，避免把收益相乘。
5. **交替重复。** 用 A/B/A/B 顺序降低温度、机器负载等漂移影响；记录冷态和热态。
6. **核对质量与成本。** 汇总性能、任务质量和设备成本，选择满足业务要求的配置。

固定并发可以观察并发扩展，但客户端会随响应变慢而降低发压速率。要找线上排队拐点，应补固定到达率实验，并纳入超时与失败请求。

### 10.4 结果表：内部实测待填

| 配置 | 平台/卡数 | 负载与样本数 | 核心变化 | 首文本 P95 | 首可播放音频 P95 | E2E P95 | Goodput | 峰值内存 | 质量/失败率 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen 基线 | 待填 | 待填 | 无 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Qwen 阶段调优 | 同基线 | 同基线 | 待填 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| DeepSeek 基线 | 待填 | 待填 | 无 | 待测 | 不适用 | 待测 | 待测 | 待测 | 待测 |
| DeepSeek 优化 | 同基线 | 同基线 | 待填 | 待测 | 不适用 | 待测 | 待测 | 待测 | 待测 |
| H3 基线 | 待填 | 待填 | 原版采样 | 不适用 | 不适用 | 待测 | 待测 | 待测 | 待测 |
| H3 系统优化 | 同基线 | 同基线 | 待填 | 不适用 | 不适用 | 待测 | 待测 | 待测 | 待测 |

H3 另记 DiT 前向次数、采样点数、媒体时长、各阶段耗时和 RTF。少步数方案另起一组表，不混入“相同模型系统优化”。

### 10.5 从现象到下一步

| 现象 | 优先假设 | 下一步证据 |
|---|---|---|
| 文本快、音频慢 | Talker/Code2Wav 排队或客户端缓冲 | 对齐首文本、首 codec、首波形、首播放事件 |
| 单请求快，并发后首音频恶化 | 阶段资源失衡、背压缺失 | 队列长度、阶段等待和内存增长 |
| 长视频理解很慢 | 视频解码、抽帧、编码 token 膨胀 | 分别计时预处理和 encoder |
| 多卡不如少卡 | 通信、重排、负载不均 | 最慢 rank 与 collective 时间线 |
| DiT 快了，MP4 仍慢 | VAE、拷贝或媒体编码 | 设备结束到客户端收齐的时间段 |
| 只在长输入 OOM | KV/latent/workspace 随 shape 增长 | 按 shape 和内存类别定位峰值 |
| 命中缓存后结果异常 | 缓存键或状态复用不完整 | 强制未命中与命中的相同输入 A/B |
| 图执行后反而变慢 | 动态 shape 回退、捕获开销或额外 padding | 命中图比例、回退原因、冷/热拆分 |

## 11. Ascend 适配时的落地重点

在昇腾环境中，按环境、模型、算子、图执行、通信和媒体处理六层展开适配。

### 11.1 三个模型的适配入口

- **DeepSeek-V4.1-Flash：**有专门的 vLLM Ascend 教程，按实际硬件选择共置、PD 分离及缓存方案。[模型部署教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)
- **Qwen3-Omni Instruct：**Omni recipe 包含 NPU 平台差异，但汇总支持表在核验时未对该条目列出 Ascend 勾选；需要核对所用分支、runner 和完整语音链路验证记录。重点关注 Instruct 的 Thinker、Talker 和 Code2Wav。[Qwen Omni recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen3-Omni.md)、[支持表](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/)
- **MiniMax H3：**专项 recipe 包含 Ascend 950PR INT8 示例，可作为该硬件配置的部署参考。[H3 recipe](https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3)

### 11.2 按链路定位问题

| 层次 | 检查内容 | 观测数据 |
|---|---|---|
| 环境 | CANN、驱动、torch_npu、vLLM、平台插件版本组合 | 可重建镜像与依赖清单 |
| 模型 | 权重格式、视觉/音频编码、位置编码、MoE、VAE | 子模块与全链路结果 |
| 算子 | dtype、布局、动态 shape、受支持范围 | profile 中真实调用与回退情况 |
| 图执行 | 捕获、编译、重编译与 shape 覆盖 | 冷启动耗时、图命中率、热态收益 |
| 通信 | HCCL 拓扑、TP/EP/序列并行与传输 | 最慢 rank、通信量与等待时间 |
| 媒体 | CPU 解码、重采样、D2H、MP4 编码 | 主机与设备统一请求时间线 |

模型实现、算子、通信、调度和媒体输出共同决定 NPU 上的端到端表现，适配时沿请求时间线逐段检查。

## 12. 分享节奏与讨论题

### 12.1 建议 70 分钟安排

| 时间 | 内容 | 希望大家带走的认识 |
|---|---|---|
| 0–7 分钟 | 术语、三个模型定位 | 多模态能力与执行方式需要分别描述 |
| 7–18 分钟 | DeepSeek 结构与缓存 | 新结构会改变 Prefill、Decode 和状态管理 |
| 18–33 分钟 | Qwen Thinker–Talker 与演示 | 首文本、首音频与持续播放分别优化 |
| 33–45 分钟 | H3 架构与官方案例 | DiT、VAE、媒体链路构成完整成本 |
| 45–60 分钟 | 内部实验与 Ascend 落地 | 先定位瓶颈，再做可复现 A/B |
| 60–70 分钟 | 讨论与问题 | 将方法映射到正在做的业务 |

### 12.2 演示建议

优先现场演示 Qwen 的文本输出与语音输出差别，展示阶段时间线和首可播放事件。H3 可用预先生成的媒体和日志讲解，避免现场加载与长时间生成占用分享节奏。

展示内部案例时，建议按以下顺序组织一页材料：

```text
业务输入与 SLA
    ↓
基线版本、硬件和任务集
    ↓
Profiler 证明的瓶颈
    ↓
一次主要改动及其机制
    ↓
同条件下的性能、质量与成本
    ↓
适用条件和下一处瓶颈
```

### 12.3 可用于现场互动的问题

1. 语音助手首文本 200 ms、首音频 2 s，先调整哪个阶段？还缺哪些证据？
2. 模型名里写 A3B，为什么不能按 3B 权重估算显存？
3. H3 单步 DiT 快了 30%，完整视频为什么只快了 10%？
4. 为什么前缀缓存命中率很高，真实线上吞吐仍可能没有提升？
5. 从 GPU 迁移到 Ascend，哪些结论是架构层可复用的，哪些必须重新测？

### 12.4 项目案例素材

分享时可补充一个亲手处理过的案例：

- 我接触三个模型时分别负责的模块：待填。
- 实际部署硬件、软件版本和适配分支：待填。
- 最有代表性的一个问题及原始日志：待填。
- 优化前后相同条件的测量数据：待填。
- 质量回归、失败案例和最终业务效果：待填。

## 附录：术语与官方参考

### 术语速查

| 术语 | 含义 |
|---|---|
| Prefill | 处理已有输入，建立后续生成所需状态 |
| Decode | 自回归生成后续 token |
| MoE / EP | 混合专家 / 专家并行 |
| TP / DP / PP | 张量并行 / 数据并行 / 流水线并行；具体框架缩写需看上下文 |
| CED / CSA2 | DeepSeek 的因果编解码结构 / 压缩稀疏注意力机制 |
| Codec / Codebook | 音频编码表示 / 离散表示使用的码本 |
| MTP | 多 token 预测；不同模型中可能承担不同职责 |
| DiT / VAE | 扩散 Transformer / 变分自编码器 |
| Latent | 经编码或生成得到的潜在表示 |
| RoPE / TM-RoPE | 旋转位置编码 / 时间对齐多模态位置编码 |
| Backpressure | 下游容量不足时限制上游继续生产 |
| PD 分离 | 将 Prefill 与 Decode 放入不同资源池执行 |

### 官方参考与阅读顺序

复现时保存源码 SHA 与模型 revision，便于后续对比。

1. [Qwen3-Omni 技术报告](https://arxiv.org/html/2509.17765v1)：重点阅读架构、语音生成、流式设计。
2. [Qwen3-Omni Instruct 模型卡](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)：输入输出能力与使用说明。
3. [DeepSeek-V4.1-Flash 技术报告](https://arxiv.org/html/2609.19969v1)：CED、CSA2、缓存与系统设计。
4. [DeepSeek-V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)：参数口径与组件说明。
5. [MiniMax H3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3)：编码器、VAE、联合生成架构与开放边界。
6. [MiniMax H3 官方仓库](https://github.com/MiniMax-AI/MiniMax-H3)：任务、部署入口和完整 2K 流程。
7. [vLLM Omni 仓库](https://github.com/vllm-project/vllm-omni)：实现和版本跟踪。
8. [Omni Quickstart](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/quickstart/)：环境匹配与 CLI 入口。
9. [Omni 支持表](https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/)：按模型和硬件核验覆盖范围。
10. [Pipeline 与部署配置](https://docs.vllm.ai/projects/vllm-omni/en/latest/configuration/stage_configs/)：拓扑和运行资源的边界。
11. [Qwen3-Omni recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen3-Omni.md)：启动、逐阶段配置、客户端与 benchmark。
12. [DeepSeek vLLM recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash)：按硬件生成部署配置。
13. [H3 vLLM Omni recipe](https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3)：任务、后端与衍生模型的配置边界。
14. [H3 官方系统优化案例](https://vllm.ai/blog/2026-09-01-minimax-h3-production-serving)：完整 MP4 口径和系统优化对照。
15. [Omni NPU 安装](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/npu/)：NPU 环境入口。
16. [DeepSeek-V4.1-Flash Ascend 教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)：昇腾模型特定部署与验证。

17. [Qwen3-Omni Thinking Ascend v0.23.0 教程](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3-Omni-30B-A3B-Thinking.html)：理解侧部署、W8A8、TP/EP 和图执行。
18. [Qwen3-Omni 多阶段优化实战](https://vllm.ai/blog/2026-07-01-qwen3-omni-optimization)：批处理、图执行、分块流水和逐项实验结果。
19. [Async Chunk 设计](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/async_chunk/)：阶段分块传递与首音频测试。
20. [Async Output 设计（v0.32.0）](https://docs.vllm.ai/projects/vllm-omni/en/v0.32.0/design/feature/omni_async_output_materialization/)：输出处理与 Decode 重叠的机制。
21. [当前 Async Output 实现](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/omni_async_output_materialization/)：Model Runner V2 的输出快照与交付。
