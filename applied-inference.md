---
layout: distill
title: "在 TPU 上部署 LLaMA 3-70B"
# permalink: /main/
description: "我们用 TPU v5e 来仔细推一遍：如何部署（serve）LLaMA 3-70B？在屋顶线视角下，不同配置的服务成本差多少？KV cache 有多大？batch size 该怎么选？推理时参数与激活是如何分片的？我们会做一些“手算级”的延迟与吞吐估算，更贴近真实生产。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 8

previous_section_url: "../inference"
previous_section_name: "第 7 部分：推理"

next_section_url: ../profiling
next_section_name: "第 9 部分：性能分析"

giscus_comments: true

authors:
  - name: Jacob Austin
    url: "https://www.jacobaustin.org/"
    affiliations:
      name: Google DeepMind
  - name: Sholto Douglas
    url: "https://x.com/_sholtodouglas"
  - name: Roy Frostig
    url: "https://cs.stanford.edu/~rfrostig/"
  - name: Anselm Levskaya
    url: "https://anselmlevskaya.com/"
  - name: Charlie Chen
    url: "https://x.com/charliexychen"
  - name: Sharad Vikram
    url: "https://sharadvikram.com/"
  - name: Federico Lebron
    url: "https://fedelebron.com/"
  - name: Peter Choy
    url: "https://x.com/pchoy95"
  - name: Vinay Ramasesh
    url: "https://x.com/vinayramasesh"
  - name: Albert Webson
    url: "https://representation.ai/"
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: "LLaMA 部署到底在忙什么？"
  - subsections:
    - name: "只看吞吐怎么想"
    - name: "那 prefill 呢？"
  - name: "可视化延迟-吞吐权衡"
  - name: "练习题"

# Below is an example of injecting additional post-specific styles.
# This is used in the 'Layouts' section of this post.
# If you use this post as a template, delete this _styles block.
_styles: >
  .fake-img {
    background: #bbb;
    border: 1px solid rgba(0, 0, 0, 0.1);
    box-shadow: 0 0px 4px rgba(0, 0, 0, 0.1);
    margin-bottom: 12px;
  }
  .fake-img p {
    font-family: monospace;
    color: white;
    text-align: left;
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }
---

*本节会讨论把 LLaMA-3 部署上线需要什么，以及它能做到多高效。和上一节“应用篇”一样，建议你先拿纸笔自己推一遍，再展开答案对照！*

## LLaMA 部署到底在忙什么？

先回忆一下 LLaMA 3-70B 的结构（可参考[第 6 节](../applied-training)）：

| **超参**                    | **取值** |
| --------------------------- | :-------: |
| $$n_\text{layers}$$ (L)     |    80     |
| $$d_\text{model}$$ (D)      |   8,192   |
| $$d_{ff}$$ (F)              |  28,672   |
| $$n_\text{heads}$$ (N)      |    64     |
| $$n_\text{kv heads}$$ (K)   |     8     |
| $$d_\text{qkv}$$ (H)        |    128    |
| $$n_\text{embeddings}$$ (V) |  128,256  |

先从一个简单问题开始：**我们该用什么硬件来部署？**答案通常是：单位成本 FLOPs 最高、也就是 FLOPs/$ 最划算的那一款。<d-footnote>这并不总成立；有时更关键的是 HBM 容量或 ICI 带宽，而不是 FLOPs。但作为启发式规则，它很好用。</d-footnote>因此，我们往往会选择 TPU v5e（当前偏推理的专用芯片；成本按 2025 年 2 月的 [Google Cloud 定价](https://cloud.google.com/tpu/pricing) 计算）：

| **硬件** | **bfloat16 FLOPs/s** | **Google Cloud 美元/小时** | **FLOPs / $** |
| ------------ | :------------------: | :-------------------------: | :-----------: |
| H100         |        9.9e14        |            $10.8            |    3.3e17     |
| v5p          |       4.59e14        |            $4.2             |    3.9e17    |
| v5e          |       1.97e14        |            $1.2             |  **5.8e17**  |

每颗 TPU v5e 只有 16GB HBM，因此我们必须把模型分得比较“碎”。先从几个关键量开始算：

**问题：**LLaMA 3-70B 的 KV cache，平均到每个 token 有多大？*假设 KV 用 int8 存储。这个量会直接限制在给定拓扑上我们能用多大的 batch size。*

{% details 想一想后点此查看答案 %}

LLaMA 3-70B 有 8 个 KV head，因此每个 token 的 KV 大小为 `2 * K * H * L = 2 * 8 * 128 * 80 = 160kB`。

**注意这个数字有多夸张！**如果序列长度是常见的 32k token，那么一条序列就要 `160e3 * 32,768 = 5.3GB / sequence`。若 BS=240，总 KV 直接变成 1.3TB！而 TPU v5e 每颗只有 16GB，因此仅仅为了“装下”这些内存就需要约 `(70e9 + 1.3e12) / 16e9 = 86` 颗 TPU v5e。也请留意：这相比 70GB 的模型参数大得离谱。

{% enddetails %}

**问题：**假设我们要用 BS=32、序列长度 8192 来部署 L3 70B，并且参数与 KV 都用 int8。总共需要多少内存？最小能用多大的 slice 来跑？

{% details 答案 %}

KV 用 int8 时是 `160e3` 字节/token，因此总 KV 内存是 `160e3 * 8192 * 32 = 41.9e9` 字节。参数是 `70e9` 字节（每个参数 1 字节）。所以总内存是 `41.9e9 + 70e9 = 112GB`。

最小 slice 至少需要 `112e9 / 16e9 = 7` 颗 TPU；四舍五入到一个更常见的规格，就是 TPU v5e `4x2`。这会非常紧，考虑到其他开销未必装得下，因此可能至少要 `4x4`（或者降低 batch size）。

{% enddetails %}

**问题：**在这个 batch size 与量化设定下，如果用 TPU v5e `4x2`，每个 decode step 的延迟大概是多少？吞吐（tokens/sec/chip）是多少？如果换成 `4x4` 呢？*假设 FLOPs 仍用 bfloat16，且一切都完全分片。*

{% details 答案 %}

我们可以直接套用上一节的公式：

$$\begin{align*}
\tiny \text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\tiny \text{Total Memory Bandwidth}}}_{\text{Attention (always bandwidth-bound)}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\tiny \text{MLP (can be compute-bound)}}
\end{align*}$$

这里的临界 batch size 大约是 120：因为参数是 int8，但 FLOPs 仍按 bfloat16。我们也可以手算右侧那个 max，但本质上是我们已经做过好几遍的计算。**因此无论 matmul 还是 FLOPs，我们都明显处在内存带宽受限区间。**

如果只看内存带宽，那么 step time 近似是 `(KV size + param size) / (8 * HBM bandwidth) = 112e9 / (8 * 8.1e11) = 17ms`。**因此理论上每步大约 17ms。**吞吐大约是 `32 / .017 = 1882 tokens/sec`，摊到每颗芯片是 `1882 / 8 = 235 tokens/sec/chip`。

这里还有个小 caveat：要检查 matmul 会不会被 ICI 卡住。此处我们可以给它分出 2 个轴，因此理论上当 $Y > 2 * F / 2200 = 2 * 28672 / 2200 = 26$ 时才会 ICI 受限；而我们完全满足，所以没问题。

如果跑在 `4x4` 上，ICI 依然不会是问题；延迟会降到 `17 / 2 = 8.5ms`，但每芯片吞吐基本不变。

{% enddetails %}

### 只看吞吐怎么想

我们再花一点时间只从“吞吐”视角思考。当我们优化吞吐时，希望进入算力受限区间——也就是尽可能吃满 TPU 的 MXU。通常意味着：batch size 越大越好，让每一步做尽可能多的工作。

**问题：**在 TPU v5e 上，如果权重与激活都用 bfloat16，那么 batch size 至少要多大才能让 matmul 进入算力受限？如果权重是 int8、但 FLOPs 仍是 bfloat16 呢？如果权重 int8 且 FLOPs 也按 int8 呢？

{% details 答案 %}

如第 7 节所述，对于任意满足 $B \ll D, F$ 的 bfloat16 matmul，有：

$$\begin{equation*}
T_\text{math} > T_\text{comms} \leftrightarrow \frac{2BDF}{2DF} \geq \frac{\text{TPU bfloat16 FLOPs/s}}{\text{HBM bandwidth}} = 240
\end{equation*}$$

当权重是 int8 时，分母少了一倍，因此变成 $2BDF / DF = 2B > 240$，也就是 $B > 120$：临界 batch size 直接减半，这对吞吐很有利！而当权重 int8、FLOPs 也按 int8 时，我们要用 TPU 的 int8 峰值 FLOPs/s：从 bfloat16 的 1.97e14 提升到 3.94e14，几乎翻倍，于是门槛又回到起点附近：约 $B > 240$。

“权重 int8 + FLOPs bfloat16”是很常见的组合：因为把参数无损量化往往比做低精度算术更容易落地。

{% enddetails %}

**问题：**如果上下文长度是 8k，并且 KV 和参数分别用 bfloat16、int8、int4 存储，那么部署 LLaMA 3-70B 的最小 TPU v5e 拓扑是多少？*这题可以把 KV cache 当成几乎不占内存。*

{% details 答案 %}

很简单：如果我们接受很小的 batch size，那么唯一的硬约束就是“参数能不能塞进 HBM”。也就是说，最少芯片数近似为 `ceil(num_params * sizeof(dtype) / HBM per TPU)`，即 `ceil(70e9 * sizeof(dtype) / 16e9)`，再向上取到一个更常见的拓扑规格（通常是 2 的倍数）：

| 数据类型 | 参数大小 | KV/token（字节） | 最少 v5e 数 | 最小可用 slice | KV 剩余 HBM（GB） | 8k 下可容纳 KV 条数 |
| :------: | :------: | :--------------: | :---------: | :------------: | :---------------: | :-----------------: |
|   bf16   |  140GB   |      324kB       |    8.75     | 4x4 = 16 chips  |        116        |         43          |
|   int8   |   70GB   |      162kB       |    4.38     |  4x2 = 8 chips  |         58        |         43          |
|   int4   |   35GB   |       81kB       |    2.81     |  2x2 = 4 chips  |         29        |         43          |

这很酷：说明如果愿意，我们甚至能把 LLaMA 70B 塞进 TPU v5e 的 2x2。唯一问题是：你会发现可容纳的 KV cache 数量很小——这就是我们的 batch size！batch 太小意味着 FLOPs 利用率会很差。所以实际我们会更愿意用更大的拓扑，把 batch size 推到 240 这种更“吃满”的区间。

{% enddetails %}

**问题：**如果我们在这些拓扑上都选“能塞得下的最大 batch size”，那么每个 generate step 的延迟大概是多少？

{% details 答案 %}

也很简单：因为我们是按“把 HBM 塞满”来挑 batch size，所以这基本就是在问：把一颗 TPU v5e 的字节量搬进 MXU 要多久。近似为 `v5e HBM / v5e HBM 带宽 = 16GB / 8.2e11 = 19ms`，也就是 **19ms/step**。如果生成的中位长度是 512 token，那么一次 decode 大概 9 秒。注意：如果 batch size 更小，延迟可以略好一些；例如只看 int4 参数时，最低延迟大约是 10ms/step，因为 HBM 不再被塞满。

{% enddetails %}

<p markdown=1 class="takeaway">**要点：**decode 延迟总能用一个简单下界来压住：把模型全部参数从 HBM 搬进 MXU 要多久。当 KV cache 较小时，你可以把每一层想象成“按块加载权重 → 计算 → 丢弃”，因此除非 batch 很大或跨设备通信很多，这个下界通常相当靠谱（往往在 1.5x 以内）。而当 batch 更大时，还必须把 KV cache 的加载也纳入模型，因为它往往会压过参数加载。</p>

类似地，在 FLOPs 受限区间（例如训练，或大 batch 推理）里，我们可以用 $$\text{Total FLOPs} / (N \cdot C) = 2 \cdot \text{param count} \cdot B / (N \cdot C)$$ 作为下界，这里假设没有任何通信开销。

**问题：**对上面这些配置来说，这样估出来的“每芯片吞吐”（queries/chip）分别是多少？*假设 decode 的中位长度是 512 token。*

{% details 答案 %}

这题很重要，因为它几乎直接对应 cost/token。

按中位 decode 长度的假设，吞吐近似是 $$B / (\text{每步延迟} \cdot \text{中位步数} \cdot N) \approx 43 / (0.019 * 512 * N)$$。也就是大约 $$(4.42 / N)$$ QPS。代入 $$N$$ 得：

|  dtype   | QPS / chip |
| :------: | :--------: |
| bfloat16 |    0.27    |
|   int8   |    0.55    |
|   int4   |    1.11    |

注意这个估算偏乐观，因为它完全忽略了前向的工作内存（激活与注意力分配的内存）。在 Flash Attention 之类优化下，这个假设不算离谱，但仍不够真实；真实数值很可能只有它的一半。若追求极致吞吐，我们大概率会把芯片数翻倍以上，并显著提高 batch size。

{% enddetails %}

**问题：**如果对上面每种情况都把拓扑翻倍，峰值吞吐会怎么变？

{% details 答案 %}

例如在 bfloat16 情况下，如果用 4x8 slice，KV cache 的可用剩余 HBM 会变成 372GB，这能把 batch size 提到 140。由于 step time 近似不变，吞吐会变成 `14.39 / num_chips`，即：

|       dtype       | QPS / chip |
| :---------------: | :--------: |
| bfloat16 (on 4x8) |    0.44    |
|   int8 (on 4x4)   |    0.90    |
|   int4 (on 2x4)   |    1.80    |

进一步扩大还会有更大收益！核心 takeaway 是：当我们被 KV cache 容量卡住时，**最小拓扑不一定是吞吐最好的拓扑**。

{% enddetails %}

**问题：**现在聊聊分片。假设我们想在 TPU v5e 4x8 上用 bfloat16 部署，生成（generation）时模型应该怎么分片？能不能避免通信受限？

{% details 答案 %}

如上一节所述，generation 时可选的分片方案基本只有一种：模型并行（model parallelism）。但它最多能做多大，才不会变成通信受限？上一节给出的粗略判据是：

$$Y > \frac{F \cdot M_Y}{2200}$$

对 LLaMA 3-70B，`F = 28,672`。如果我们用 2 个轴做模型分片，那么阈值大约是 $$Y = 28672 \cdot 2 / 2200 = 26$$。因此一般来说，最多能扩到大约 16 颗芯片而不至于通信受限——也就是说你可以用 `4x4`，但很难用 `4x8`。并且由于计算与通信并不能完美重叠，这个估算本身也偏乐观。

**要点：只靠纯模型并行，我们实际上没法在 4x8 上部署。**这里最稳妥的上限是 `4x2`，_也许_ `4x4`。

不过，我们也提过：当 batch 很小时，做更多模型并行通常不会显著伤吞吐，因为此时模型往往是内存带宽受限而不是 FLOPs 受限。之前我们给过一个经验：大致是 $Y \approx F / (8\cdot B)$。因此如果 batch size=64，理论上可做到 `Y = 28,672 / (8 * 64) = 56` 路模型并行才会 ICI 受限。为了 sanity check，我们可以看单次 matmul 的 $T_\text{ici comms}$、$T_\text{hbm comms}$ 与 $T_\text{math}$。显然有：

$$\begin{align*}T_\text{ici comms} = \frac{2BD}{W_\text{ici}} && T_\text{hbm comms} = \frac{2DF}{Y \cdot W_\text{hbm}} && T_\text{math} = \frac{2BDF}{Y \cdot C}\end{align*}$$

对 `4x8`（32 颗芯片）而言，$T_\text{ici comms}$ = `(2 * 64 * 8192) / 9e10 = 11us`，$T_\text{hbm comms}$ = `(2 * 8192 * 28,672) / (32 * 8.1e11) = 18us`，而 $T_\text{math}$ = `(2 * 64 * 8192 * 28,672) / (32 * 1.97e14) = 4us`。因此理论上我们仍然是 HBM 带宽受限——这其实是好消息！*注意：从吞吐角度看，从 `4x4` 扩到 `4x8` 可能并不划算，但它确实能降低延迟。*

如果我们看 int8 与 int4 的配置，那么纯模型并行是可行的。也就是说，我们来到了一个很关键的节点：量化带来的优势不只是“FLOPs 更快”，它还能让我们在变成通信受限之前，用上更大的 batch size。**所以结论是：我们在 4x8 上很难做到峰值吞吐，但对 int8/int4 配置，纯模型并行是可行的。**

{% enddetails %}

<p markdown=1 class="takeaway">**小提示：**有用的模型并行上限，取决于 $$d_{ff}$$ 以及你用多少个轴来分片。这个上限通常在 8～32 之间（随模型规模变化）。你当然可以继续往上扩，以吞吐为代价换取更低延迟。</p>

### 那 prefill 呢？

前面我们几乎没讨论 prefill，因为它相对简单。这里把几个概念串起来，从端到端视角看一眼整体。

**问题：**假设 prefill 阶段的 FLOPs 利用率能做到 40%。在 16 颗 TPU v5e 上，长度为 8192 的 prefill 大约要多久？

{% details 答案 %}

在 8k token 这个量级下，我们是稳稳的算力受限，所以只要算 FLOPs 就行。模型参数是 `70e9`，因此一次 forward 约做 `2 * 70e9 * B` FLOPs。按 40% MFU（FLOPs 利用率）计算，时间约为 `2 * 70e9 * 8192 / (16 * 1.97e14 * 0.4) = 0.91s`。和我们前面看到的数字比起来，这其实相当“久”！

{% enddetails %}

**问题：**假设 prefill 的中位长度是 8192 token，decode 的中位长度是 4096 token，generate 的 batch size 是 32。平均每个 step 会有多少条序列完成？平均每个 step 会从 KV cache 里淘汰多少 token？

{% details 答案 %}

这题不难：中位 decode 长度是 4096 token，因此一条序列大约每生成 4096 个 token 就会结束一次。batch size=32 意味着每个 step 平均会有 `32 / 4096` 条序列被淘汰。由于 KV cache 长度约为 `8192 + 4096`，所以每步淘汰的 token 数约为 `32 * (8192 + 4096) / 4096 = 96`。一般公式是 $B * (P + G) / G$，其中 $P$ 和 $G$ 分别是 prefill 与 generate 的长度。

{% enddetails %}

**问题：**假设我们做解耦式（disaggregated）服务：prefill 的中位长度 8192，decode 的中位长度 512；并且按上面 bfloat16 算出的 prefill/generate 延迟。为了让两边都“吃满”，prefill:generate 的 server 数量比例应该是多少？

{% details 答案 %}

这题挺有意思。令 $P$ 为 prefill server 数、$G$ 为 generate server 数。端到端是个典型“流水线”问题：输入序列的速率大约是 `P / prefill_latency`，消费序列的速率大约是 `B * G / (generate_latency * median_decode_length)`。我们前面算出 prefill 每步约 `910ms`，generate 每步约 `19ms`（batch size 43，这里就当成 32）。于是需要满足 `P / 0.91 = 32 * G / (0.019 * 512)`，也就是 `P = 3G`：**prefill server 大约要是 generate server 的 3 倍**，两边才能同时饱和。

{% enddetails %}

## 可视化延迟-吞吐权衡

继续以 LLaMA 70B 为例，我们来看 generation 阶段在不同 batch size 下的延迟与吞吐。就像上一节对 PaLM 模型展示的那样，这会形成吞吐/延迟的 Pareto 前沿。这里假设 16 路张量并行——这是在 MLP 块里仍能保持算力受限时，一个比较合理的上限。我们使用 TPU v5e 4x4 拓扑。**滑块可以调序列长度，方便你观察 KV cache 变大后的影响。**

<div class="l-page">
  <iframe src="{{ 'assets/plotly/pareto.html' | relative_url }}" frameborder='0' scrolling='no' height="400px" width="100%"></iframe>
</div>

* **看一眼成本与延迟之间的权衡有多夸张。**以每 token 延迟翻倍为代价，单位 token 成本可以下降近 100 倍。另外，延迟会从小 batch 时的 5.5ms 一路拉到大 batch 时的 20ms。
* 注意：当上下文是 2k 时，吞吐在碰到 BS=120 的屋顶线后基本会“封顶”在约 1 token/ms/chip（这里是 120，因为权重 int8 但 FLOPs 仍是 bf16）。但随着序列长度增大，我们的显存装不下这么大的 batch，就永远到不了完全饱和点。
* 注意：在相同吞吐下，大 batch 的延迟会高得多，因为 KV 加载会取代参数加载成为主导。

为了更清楚地理解，我们把成本与延迟拆成三部分：参数加载时间、KV 加载时间、FLOPs 时间。红色扇区是我们预计 MLP 块会进入算力受限的区域。

<div class="l-page">
  <iframe src="{{ 'assets/plotly/latency_breakdown_log.html' | relative_url }}" frameborder='0' scrolling='no' height="400px" width="100%"></iframe>
</div>

这张图很“有戏”。你会看到：一开始延迟几乎全是参数加载；直到 batch 足够大，FLOPs 与 KV 加载才逐渐变得重要。更关键的是：当序列长度超过 2048 时，我们花在 KV cache 加载上的时间比 FLOPs 还多！**因此，虽然增大 batch 能提升硬件利用率，但在长上下文下，KV 加载几乎总会主导总 step time。**

<p markdown=1 class="takeaway">**要点：**对 LLaMA 3-70B 来说，在这些配置里我们几乎处处被 KV cache 的内存带宽卡住（也就是 HBM 受限）。这凸显了“把 KV cache 做小”对 generation 吞吐有多重要。同时也再次说明：延迟/吞吐的权衡依然非常剧烈。</p>

{% details 这段代码其实很简单 %}

下面是计算这些屋顶线的代码：

```py
import numpy as np

num_chips = 16  # we fix 16 as the amount of total model parallelism we do
param_size = 70e9  # int8 means 1 byte per param
sequence_length = 8192  # can vary this

hbm_bandwidth = 8.20E+11  # v5e
flops = 1.97E+14  # v5e

param_size = bytes_per_param * param_count

def kv_cache_size(bs):
    return 2 * bs * 128 * 8 * 80

def min_topology(bytes):
    return 2 ** np.ceil(np.log2(bytes / 16e9))

def get_max_batch_size(max_num_chips: int = 16):
  # for num_chips in topo_sizes:
  batch_sizes = np.arange(1, 1024, 4)
  kv_sizes = kv_cache_size(sequence_length * batch_sizes)
  num_chips = min_topology(kv_sizes + param_size)
  max_idx = np.where(num_chips <= max_num_chips)[0][-1]
  return max_idx

max_idx = get_max_batch_size(num_chips, sequence_length, param_size)  # get the largest batch size that can fit
batch_sizes = np.arange(1, 512, 1)[:max_idx]
kv_sizes = kv_cache_size(sequence_length * batch_sizes)

kv_comms_time = kv_sizes / (num_chips * hbm_bandwidth)

param_comms_time = param_size / (num_chips * hbm_bandwidth)
param_comms_time = np.asarray([param_comms_time] * batch_sizes.shape[0])

flops_time = 2 * param_count * batch_sizes / (num_chips * flops)  # roughly true in a 2ND sense

mlp_time = np.maximum(flops_time, param_comms_time)
attn_time = kv_comms_time  # always bandwidth-bound for generate

latency = 1000 * (mlp_time + attn_time)
throughput = batch_sizes / (latency * num_chips)
```

注意我们如何把延迟非常明确地拆成两部分：KV 加载与参数加载；并且延迟总是由 FLOPs 与通信/带宽两者中的较大者决定。

{% enddetails %}

## 练习题

下面是一些练习题。有些内容在上面已经算过，但重复一遍可能更有助于掌握。

**问题 1：**LLaMA 3-405B 每个 token 的 forward 需要多少 FLOPs？假设算力受限，在 TPU v5e 上用 N 颗芯片做一次 forward 的下界是多少？如果通信受限又是多少？*忽略“模型单芯片塞不下”这个现实问题。*

**问题 2：**假设我们用 int8 权重与 int8 KV cache，以 BS=240 部署 LLaMA 3-8B。（a）模型参数（b）KV cache（c）峰值工作激活（粗略）分别占多少字节？最小能跑在多大的拓扑上？

**问题 3：**如果要在 TPU v5e 上部署 LLaMA 3-405B，假设权重 int8、FLOPs 用 bfloat16，并且硬性要求 15ms/token 以内，你能做到的最高吞吐配置是什么？理论上的最小 step time 是多少？

<h3 markdown=1 class="next-section">第 8 部分到这里结束！第 9 部分会深入 XLA 与 TPU profiling，请点 [这里](../profiling)。</h3>
