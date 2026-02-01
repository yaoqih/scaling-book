---
layout: distill
title: "Transformer 推理全解"
# permalink: /main/
description: "Transformer 的推理和训练非常不一样，其中一个原因是推理多了一个全新目标：延迟。我们会从“从模型里采样一个新 token”讲起，一路推到如何把大模型高效扩展到多个加速器 slice，并作为推理引擎的一部分稳定运行。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 7

previous_section_url: "../applied-training"
previous_section_name: "第 6 部分：训练 LLaMA 3"

next_section_url: ../applied-inference
next_section_name: "第 8 部分：部署 LLaMA 3-70B"

bibliography: main.bib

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
  - name: "Transformer 推理基础"
  - subsections:
    - name: "我们到底要优化什么？"
    - name: "线性算子：我们被什么卡住？"
    - name: "那注意力呢？"
    - name: "LLM 延迟与吞吐的理论估算"
    - name: "内存又怎样？"
    - name: "用 LLaMA 2-13B 做个延迟/吞吐算账"
  - name: "提升生成吞吐与延迟的技巧"
    id: tricks-for-improving-generation-throughput-and-latency
  - name: "把推理拆到多个加速器上"
  - subsections:
    - name: "Prefill（预填充）"
    - name: "Generation（生成）"
    - name: "KV cache 的分片"
  - name: "设计一个高效的推理引擎"
  - subsections:
    - name: "连续 batching"
    - name: "前缀缓存"
    - name: "看一个实现：JetStream"
  - name: "练习题"
  - name: "附录"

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

## Transformer 推理基础

你已经训练好了一个 Transformer，现在想让它生成新序列。_说到底，benchmark 分数上涨、loss 曲线下降，都只是“上路之前的代用指标”；真正见真章还是得看推理跑起来后到底能干什么。_<d-footnote>历史上有个很有意思的事实：你可以在完全不碰推理代码的情况下做相当多的 Transformer 研究——基于打分的选择题类 benchmark 往往不需要完整的 KV cache 或 generation loop。于是尤其在研究型代码库里，推理路径经常留着很多“低垂的果子”。</d-footnote>

采样在概念上很简单：输入一段序列，Transformer 会输出 $$\log p(\text{next token}_i \vert \text{previous tokens})$$，也就是所有候选下一个 token 的 log-prob。我们从这个分布里采样得到一个新 token，把它 append 到序列末尾，重复这个过程，就得到 prompt 的续写。

{% include figure.liquid path="assets/img/naive-inference.png" class="img-fluid" caption="<b>图：</b> 朴素的 Transformer 采样。蓝色 logits 给出下一个 token 的分布，我们从中采样。注意每一步都会重新处理整个前缀，因此整体复杂度是 $\Theta(n^2)$。" %}

上面描述的是朴素实现：能跑，但**实践中几乎没人这么做**。原因很简单：每生成一个 token 都要把整个序列重新跑一遍。为了生成 $$n$$ 个 token，这个算法在 FFW 上是 $$O(n^2)$$，在注意力上甚至是 $$O(n^3)$$！

**怎么避免？** 关键观察是：一个 token 只会在点积注意力里“看历史”。因此我们可以把每次前向的一些中间激活缓存起来，让后续步骤不再重算之前的 token。具体而言：把每个 token 的 key/value 投影写进一个新的数据结构：**KV cache**。当历史 token 的 key/value 已经保存后，未来 token 只需要算 $$q_i \cdot k_j$$，而不需要对“历史 token 本身”再做任何 FLOPs。很神奇！

因此推理可以分成两件事：

* <b style="color: red;">Prefill（预填充）</b>：给定一个长 prompt，把 prompt 的所有 token 一次性跑完，并把得到的激活（主要是 key/value 投影）保存到 **KV cache**。同时保存最后一个 token 的 logits。
* <b style="color: blue;">Generation（生成）</b>：给定 KV cache 和上一轮 logits，按 token 逐步采样：采一个 token，把这个 token 再喂回模型，得到下一步 logits；同时把新 token 的 key/value 追加到 KV cache。重复直到遇到 `<EOS>` 或到达长度上限。

下面是带 KV cache 的采样示意图：

{% include figure.liquid path="assets/img/cached-inference.png" class="img-fluid" caption="<b>图：</b> 使用 KV cache 的高效采样流程。<b style=\"color: red;\">Prefill</b> 处理 prompt 并把每个 token 的 key/value 激活写入缓存。<b style=\"color: blue;\">Generation</b> 读取缓存（以及最后一个 token 的 logits），采样一个新 token，把它送进模型，对 KV cache 做 attention，并把新 token 的 key/value 追加回缓存。这样在 MLP block 上是 $O(n)$ 的。" %}

使用 KV cache 后，生成 $$n$$ 个 token 的复杂度降为：FFW 上 $$O(n)$$，注意力上 $$O(n^2)$$（因为不再重算历史 token）。不过，生成一个序列仍然需要很多次前向——你在用 Gemini/ChatGPT 时看到的“逐字流式输出”，本质上就是在对一个巨大模型做一次次（部分缓存的）Transformer 调用：通常每个 token 对应一次 decode step。

你很快会看到：<b style="color: red;">prefill</b> 与 <b style="color: blue;">generation</b> 是完全不同的野兽——Transformer 推理其实是“一章两题”。并且相比训练，KV cache 也是一个全新的复杂度来源。

### 我们到底要优化什么？

继续之前，先强调推理里一个完全“新增”的目标：延迟。训练时我们主要关心吞吐（每秒处理多少 token，**按每芯片**算）；推理时我们还得关心“出 token 的速度”（包括 **首 token 延迟 TTFT** 与 **每 token 延迟**）。例如：

* **离线批量推理**（评测、数据生成）只关心总体成本/吞吐，对单条样本的延迟基本无感。
* **聊天界面/流式任务**希望在规模化时仍然便宜，同时 TTFT 低、生成速度要超过人类阅读速度。
* **端侧推理**（比如你电脑上的 `llama.cpp`）通常一次只服务一个人，希望在各种硬件约束下做到尽可能低的延迟。

最大化硬件利用率（MFU）仍然很重要，能降低成本并改善 TTFT；但不同于训练，它**不一定**在所有场景下都直接等价于“单个用户更好的体验”。很多优化（硬件/系统/模型结构层面）会在延迟、吞吐、上下文长度甚至模型质量之间做权衡。

### 更细粒度地看 Transformer

到目前为止我们更多把 Transformer 当成一串前馈块。对 FLOPs 与内存做一阶估算时这常常够用，但对推理来说还不够精细。<d-footnote>你会发现推理比训练“娇气”得多：FLOPs 更少、更难 batch、对延迟更敏感；KV cache 也让推理复杂了很多。</d-footnote>如[第 4 部分](../transformers)所示，一个 Transformer 的前向主要由三类东西组成：

1. **一堆线性算子**：包括 MLP（$W_{in}$、$W_{out}$），以及注意力的 QKV 投影与输出投影（$W_Q$、$W_K$、$W_V$、$W_O$）。它们都需要：从 HBM 读权重与一批激活、做 FLOPs、把结果写回 HBM。
2. **点积注意力**：从 HBM 读一批 KV 投影与一批 Q 激活，做内积与 softmax，写回注意力输出。
3. **其他杂项**：LayerNorm、激活函数、token 采样、更新 KV cache、位置编码等。它们也做 FLOPs，但通常被上面两类主导或被 fusion 进去了。

接下来几节我们会在 prefill 与 generation 的背景下分别看这些组件，并判断性能最可能被什么卡住。在单个加速器上，我们到底是算力受限还是带宽受限？你会看到：prefill 与 generation 的答案差别非常大。

### 线性算子：我们被什么卡住？

无论线性算子是在 MLP 还是在 attention 里，它们在抽象上都类似；差别主要来自 batch size 影响的算术强度。我们在[第 1 部分](../roofline)推过这套数学，但这里值得再复习一遍。看一个 matmul：$\text{bf16[B, D]}$ 的激活 batch 乘上 $\text{bf16[D, F]}$ 的权重矩阵。这可以是 MLP 的大矩阵（$W_\text{in}$ 或 $W_\text{out}$），也可以是注意力的较小投影矩阵（$W_Q$、$W_K$、$W_V$、$W_O$）。为了做这次 matmul，我们要把两份数组从 HBM 送进 MXU，做乘法，再把结果写回 HBM。和之前一样：

$$T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} = \frac{2BDF}{\text{Accelerator FLOPs/s}}$$

$$T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} = \frac{2BD + 2FD + 2BF}{\text{Bandwidth Bytes/s}}$$

TPU/GPU 通常可以边加载边计算，因此想算力受限，需要 $$T_\text{math} \geq T_\text{comms}$$，即：

$$\frac{2BDF}{2BD + 2DF + 2BF} \geq \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \underset{\text{TPU v5e}}{=} \frac{1.97E+14}{8.20E+11} = 240$$

右边是硬件的算术强度。假设 $D$ 与 $F$ 远大于 $B$（通常 batch 最多几百，而 $D$、$F$ 常 >10k），我们可用 $2BD + 2DF + 2BF \approx 2DF$ 化简，得到：

$$\begin{align*}
\frac{2BDF}{2BD + 2DF + 2BF} \approx \frac{2BDF}{2DF} \geq \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} \\
\underset{\text{TPU v5e}}{=} \frac{1.97E+14}{8.20E+11} \implies B \geq 240 = B_{\text{crit}}
\end{align*}$$

如果我们把权重量化、或用更低精度做 matmul，这个临界 batch 会变化。例如：把权重量化到 int8 或 fp8，$B_\text{crit}$ 会减半；如果 FLOPs 也用 int8 或 fp8，$B_\text{crit}$ 会翻倍。令 $\beta=\text{bits per param}/\text{bits per activation}$，$\alpha_\text{hbm}=C/W_\text{hbm}$，则临界 batch size 为 $B_\text{crit}=\beta\alpha_\text{hbm}$。

<p markdown=1 class="takeaway">**要点：**Transformer 的 matmul 在每副本的 **token** batch size 大于 $B_\text{crit} = C/W_\text{hbm} \cdot (\text{bits per param} / \text{bits per activation}) = \beta \cdot \alpha_\text{hbm}$ 时才算力受限。对 TPU v5e 的 bf16 激活，这个值是 240 token；对 H100 大约是 280 token。</p>

训练时，由于同一份权重会被一个很大的 batch 反复复用，因此所有 matmul 的算术强度都很高。**这个高算术强度会延续到 prefill**，因为用户 prompt 往往有几百甚至上千 token。TPU v5e 的硬件算术强度是 240，因此如果一个长度超过 240 的序列在 bf16 下喂进稠密模型，我们大致会期待：线性算子都是算力受限，一切都很舒服。更短的 prompt 当然也可以通过把多个 prompt batch 在一起提高利用率，但通常没那么必要。

<p markdown=1 class="takeaway">**要点：**prefill 阶段，几乎所有矩阵乘法基本都算力受限。因此最大化硬件利用率（MFU）基本就等价于最大化吞吐/芯片（成本）以及降低 TTFT。除非 prompt 极短，否则“按 prompt 维度再去 batch”往往只会增加延迟，换来很小的 prefill 吞吐提升。</p>

但 generation 不一样：对每条请求，我们只能一 token 一 token 地做前向，因为步骤之间存在严格的串行依赖。因此想提高利用率，通常只能把多条请求 batch 在一起，并行到 batch 维。我们后面会展开：在不显著伤害延迟的情况下把大量并发请求 batch 起来并不容易。于是 **generation 更难把硬件 FLOPs 喂满**。

<p markdown=1 class="takeaway">**要点：**generation 阶段，线性/前馈部分要算力受限，token 总 batch size 必须超过 $B_{\text{crit}}$（TPU v5e bf16 参数下为 240）。但 generation 是逐 token 串行的，这要求我们同时服务很多并发请求做 batch，而这很难！</p>

*你可以感受一下这个数字有多大：* generation 的 batch=240 意味着 240 条并发请求同时生成，并且每条请求都有自己的 KV cache（稠密模型）。这在实践中很难做到，除非是某些纯吞吐导向的批量推理场景。相比之下，prefill 推 240+ token 很常见；当然当模型更稀疏时也需要小心。

**这个阈值会随量化与硬件而变。** 很多加速器在低精度下能提供更高算力。例如：权重 int8、计算 bf16 时，临界 batch 会降到 120；若激活 int8 且参数 int8，则又回到 240（因为 TPU v5e 的 int8×int8 峰值约 400 TOPs/s）。

### 那注意力呢？

点积注意力会更复杂，尤其要把 KV cache 算进去。我们先看单个注意力 head、纯 MHA 的情况。在一次 Flash Attention fusion 里，我们（做了一些简化）<d-footnote>我们在这里略过了 softmax、mask 等非 matmul FLOPs。它们理论上应该能与计算或 HBM 读取重叠，但在某些 TPU 世代上实现并不容易。这些细节不改变主结论——KV cache 通常是带宽受限——但仍值得关注。</d-footnote>：

1. 从 HBM 读取 $Q$ 激活：$\text{bf16[B, T, D]}$。
2. 从 HBM 读取 KV cache：两份 $\text{bf16[B, S, D]}$（K 与 V）。
3. 做 $$QK$$ matmul：$2BSTD$ FLOPs。Flash Attention 不需要把 $\text{bf16[B, S, T]}$ 的注意力矩阵写回 HBM。
4. 做 $$AV$$ matmul：再做 $2BSTD$ FLOPs。
5. 把输出 $\text{bf16[B, T, D]}$ 写回 HBM。

合起来可得：

$$\text{Multiheaded Attention Arithmetic Intensity} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S+T}$$

prefill 时是自注意力，因此 $S=T$，化简为 $T^2/2T=T/2$。这很好：**prefill 的注意力算术强度是 $\Theta(T)$**，因此只要序列足够长，就很容易算力受限。

但 generation 时，序列维度很小，且 $B$ 与 $D$ 会抵消，我们可以近似：

$$S \gg T = 1 \implies \frac{ST}{S+T} \approx 1$$

这就很糟：generation 的注意力算术强度几乎没法提升。我们做很少 FLOPs，却要加载很大的 KV cache。**因此注意力基本总是内存带宽受限！**

<p markdown=1 class="takeaway">**要点：**prefill 阶段，只要序列长度还算合理（大致 $\gt 480$ token），注意力通常算力受限；generation 阶段算术强度很低且近似常数，因此几乎总是内存带宽受限。</p>

*直觉上为什么？* 线性部分容易算力受限，是因为参数（带宽大户）会被一个 batch 反复复用；但 KV cache 是“一条请求一份”，batch 越大就意味着 KV cache 越多。除非做很激进的结构改动，我们在这里几乎总是内存受限。

这也意味着：当参数内存开始接近 KV cache 内存时，batch 再变大对吞吐会出现明显的边际收益递减。递减的程度取决于“单序列的参数字节数”和“KV cache 字节数”的比值，大约是 $2DF/SHK$。又因为 $HK\approx D$，所以它大致取决于 $F$ 与 $S$（序列长度）的比值，同时也会受到“让 KV cache 变小”的结构改动影响（马上就讲）。

### LLM 延迟与吞吐的理论估算

基于上面的数学，我们可以给优化目标一个相当不错的上下界。**（如果整章你只想带走一个东西，那就是下面这条。）** generation 时，常见的是小 batch size。此时我们可以把“每 step 延迟”的下界写成：注意力与 MLP 都是内存带宽受限：

$$\begin{equation*}
\text{Theoretical Min Step Time} = \frac{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}{\text{Total Memory Bandwidth}}
\end{equation*}$$

对应的吞吐上界（tokens/s）：

$$\begin{equation*}
\text{Theoretical Max Tokens/s} = \frac{\text{Batch Size} \times \text{Total Memory Bandwidth}}{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}
\end{equation*}$$

当 batch 变大时，MLP 的参数加载最终会被 FLOPs 主导，因此更一般的表达是：

$$\begin{align}
\tiny \text{Theoretical Step Time (General)} = \underbrace{\frac{\text{Batch Size} \times \text{KV Cache Size}}{\tiny \text{Total Memory Bandwidth}}}_{\text{Attention（总是带宽受限）}} + \underbrace{\max\left(\frac{2 \times \text{Batch Size} \times \text{Parameter Count}}{\text{Total FLOPs/s}}, \frac{\text{Parameter Size}}{\text{Total Memory Bandwidth}}\right)}_{\tiny \text{MLP（可能算力受限）}}
\end{align}$$

注意力这一项（左边）永远不会算力受限，因此不需要 FLOPs 屋顶线。这些式子很适合做手算级估算，比如：

<b markdown=1 style="color: #57cf57;">小测验：</b> 假设我们要在 TPU v5e 4x4 slice 上，从一个 30B 参数的稠密模型中做一次 generation step，batch size 为 4 token；权重 int8、FLOPs bf16；上下文 8192；KV cache 为 100kB/token。这个操作的合理延迟下界是多少？如果 batch size 是 256 token 呢？

{% details 点此查看答案 %}

**答案：** int8 参数大小为 30e9 字节；KV cache 为 `100e3 * 8192 = 819MB`（每条请求）。有 16 颗芯片，每颗带宽 `8.1e11` bytes/s、bf16 算力 `1.97e14` FLOPs/s。按上面公式：小 batch 时 step time 下界约为 `(4 * 819e6 + 30e9) / (16 * 8.1e11) = 2.5 ms`。当 batch=256 时，MLP 进入算力受限区间，因此 step time 约为 `(256 * 819e6) / (16 * 8.1e11) + (2 * 256 * 30e9) / (16 * 1.97e14) = 21ms`。

{% enddetails %}

可以看到吞吐与延迟之间存在明显 tradeoff：小 batch 快但硬件利用率低；大 batch 慢但更省钱。下面是一些老 PaLM 模型在不同 batch size/topology 下的延迟-吞吐 Pareto 前沿（来自 [ESTI 论文](https://arxiv.org/pdf/2211.05102)<d-cite key="esti"></d-cite>）：

{% include figure.liquid path="assets/img/latency-cost.png" class="img-fluid" caption="<b>图：</b> 多个 PaLM 模型的吞吐（可理解为成本）与延迟的 Pareto 前沿。芯片数（C）与 batch size（B）会让你沿着前沿移动；但绿色点（PaLM 540B：C=32、B=16）是个例外：可用内存限制导致无法支撑更好的 batch size，从而吞吐变差。注意吞吐通常在 batch 240 左右开始趋于平缓。int8 权重能提供更好的“延迟-吞吐折中”，但不一定提升最大吞吐。" %}

除了把 batch size 当作调节旋钮，我们有时也会更偏向“更大的拓扑”而不是更小的：当 HBM 限制让我们无法支撑理想 batch 时，更大拓扑能提供更多总 HBM，从而装下更大 batch。下一节（[第 8 部分](../applied-inference)）会更具体地展开。

<p markdown=1 class="takeaway">**要点：**如果你关心 generation 吞吐，就尽量用尽可能大的 per-chip batch。只要 per-chip batch 超过 TPU 的算术强度阈值（$B_\text{crit}$，通常 120 或 240），吞吐就接近最大值；你可能需要增大拓扑来支撑这个 batch。更小 batch 会换来更低延迟，但吞吐会下降。</p>

{% details 从硬件角度还有一些“碎碎念”，点这里。 %}

上面这些非常理论化。实践里我们往往看不到那么“尖锐”的屋顶线，主要原因包括：

* 假设 HBM 读取能与 FLOPs 完美重叠并不现实：编译器（XLA）会翻车。
* 对分片模型，XLA 也经常无法高效把“模型分片的 matmul 的 ICI 通信”与 FLOPs 重叠，于是线性算子在 $$\text{BS}=32$$ 左右就开始出现显著的延迟损失。
* 即便 batch size 已超过理论屋顶线，吞吐仍可能继续有一些提升（因为重叠并不完美）；但把理论屋顶线当作启发式仍很有用。

{% enddetails %}

### 内存又怎样？

我们已经看了带宽与 FLOPs，但还没系统看内存。推理的内存图景与训练很不同，关键就在于 KV cache。我们用一个真实模型（LLaMA 2-13B）来算账：

| hyperparam         | value  |
| ------------------ | ------ |
| L (num_layers)     | 40     |
| D (d_model)        | 5,120  |
| F (ffw_dimension)  | 13,824 |
| N (num_heads)      | 40     |
| K (num_kv_heads)   | 40     |
| H (qkv_dim)        | 128    |
| V (num_embeddings) | 32,000 |

推理时什么在吃内存？首先当然是参数。参数量拆开算：

| param            | formula                                                                                                                            | size (in bytes)                                                |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| FFW params       | d_model<sup>2</sup> x ffw_multiplier x 3（SwiGLU 的 gate/up/down）x n_layers                                                      | 5,120 x 5,120 x 2.7 x 3 x 40 = **8.5e9**                       |
| Vocab params     | 2（输入/输出 embedding）x n_embeddings x d_model                                                                                   | 2 x 32,000 x 5,120 = **0.3e9**                                 |
| Attention params | [2（q 与输出）x d_model x n_heads x d_qkv + 2（k 与 v）x d_model x n_kv_heads x d_qkv] x n_layers                                | (2 x 5,120 x 40 x 128 + 2 x 5,120 x 40 x 128) x 40 = **4.2e9** |

合计 8.5e9 + 4.2e9 + 0.3e9 = **13e9 参数**，符合预期。训练时我们可能把参数存 bf16、优化器状态存 fp32，内存大约 100GB；但相比 TB 级的 activation checkpoint，这就小多了。

**推理有什么不同？** 推理时我们只需要存一份参数（例如 bf16），这只要 26GB；而且量化后往往还可以更小。没有优化器状态，也没有梯度。由于不需要为反向保留激活，我们的激活占用对 prefill 与 generation 都很小。prefill 8k token 时，一份激活大约是 `8,192 x 5,120 x 2 bytes = 80MB`。更长上下文也可以拆成多次小前向，因此不成问题；generation token 更少，激活更可忽略。<d-footnote>尤其是 Flash Attention 避免物化注意力矩阵。</d-footnote>

**真正的不同是 KV cache。** 它存的是历史 token 的 key/value 投影，大小只受最大上下文长度限制。对 $$T$$ 个 token，总大小为：

$$\text{KV cache size} = 2 \cdot \text{bytes per float} \cdot H \cdot K \cdot L \cdot T$$

其中 $$H$$ 是 head 维度，$$K$$ 是 KV head 数，$$L$$ 是层数，2 表示 K 与 V 两份。

**它会膨胀得非常快**，即便 batch 与上下文都不算夸张。对 LLaMA-13B：单条 8192 token 的 KV cache（bf16）是：

$$8192\ (T) \times 40\ (K) \times 128\ (H) \times 40\ (L) \times 2\ (\text{bytes}) \times 2 = 6.7 \text{GB}$$

**只要 4 条请求的 KV cache 就能超过参数内存！** 说明一下：LLaMA 2 并没有针对长上下文的 KV cache 做优化（不一定总这么糟，像 LLaMA-3 通常 $K$ 更小），但这个例子很有代表性：KV cache 绝对不能在内存/延迟估算里忽略。

### 用 LLaMA 2-13B 做个延迟/吞吐算账

假设我们在 8 张 TPU v5e 上做 generation，并且“理想地”高效实现，在不同 batch size 下会怎样？我们把 batch size 一直算到前面线性算子推导出的临界 batch（240），对应最大理论吞吐。

| Batch Size                        |      1 |      8 |     16 |     32 |     64 |    240 |
| :-------------------------------- | -----: | -----: | -----: | -----: | -----: | -----: |
| KV Cache Memory (GiB)             |    6.7 |   53.6 |  107.2 |  214.4 |  428.8 |   1608 |
| Total Memory (GiB)                |   32.7 |   79.6 |  133.2 |  240.4 |  454.8 |   1634 |
| Theoretical Step Time (ms)        |   4.98 |  12.13 |  20.30 |  36.65 |  69.33 | 249.09 |
| Theoretical Throughput (tokens/s) | 200.61 | 659.30 | 787.99 | 873.21 | 923.13 | 963.53 |

8 张 TPU v5e 合计有 128GiB HBM、6.5TiB/s HBM 带宽（每张 0.82TiB/s）以及 1600TF/s 计算。

对这个模型而言，增大 batch size 确实能提高吞吐，但边际收益递减得很快。batch>16 就会 OOM；想接近 240 需要多一个数量级的内存。更大的拓扑可以改善延迟，但单芯片吞吐我们已经撞墙了。

现在假设参数量不变，但我们“魔法般”把 KV cache 缩小 5 倍（例如用 1:5 的 [GMQA](#tricks-for-improving-generation-throughput-and-latency)，也就是 40 个 Q head 共用 8 个 KV head——下一节会解释）：

| Batch Size                        |      1 |        8 |       16 |       32 |       64 |      240 |
| :-------------------------------- | -----: | -------: | -------: | -------: | -------: | -------: |
| KV Cache Memory (GiB)             |   1.34 |    10.72 |    21.44 |    42.88 |    85.76 |    321.6 |
| Total Memory (GiB)                |  27.34 |    36.72 |    47.44 |    68.88 |   111.76 |    347.6 |
| Theoretical Step Time (ms)        |   4.17 |     5.60 |     7.23 |    10.50 |    17.04 |    52.99 |
| Theoretical Throughput (tokens/s) | 239.94 | 1,429.19 | 2,212.48 | 3,047.62 | 3,756.62 | 4,529.34 |

KV cache 变小后，吞吐依然会递减，但理论吞吐/芯片可以持续提升到 batch=240。我们能塞下更大的 batch（比如 64），并且所有 batch 下的延迟都更好。延迟、最大吞吐、最大 batch size 都显著改善！事实上后续 LLaMA 世代确实用了类似优化：LLaMA-3 8B 有 32 个 query head、8 个 KV head（[来源](https://huggingface.co/MaziyarPanahi/Llama-3-13B-Instruct-v0.1/blob/dfdeb40bdb2c149dfa399ea2be0d56eb120f0831/config.json)）。

<p markdown=1 class="takeaway">**要点：**除了参数之外，KV cache 的大小也深刻影响模型最终的推理性能。我们需要用结构设计 + runtime 优化把它控制住。</p>

## 提升生成吞吐与延迟的技巧 {#tricks-for-improving-generation-throughput-and-latency}

从 [Attention is All You Need](https://arxiv.org/abs/1706.03762) 起，围绕推理效率（特别是 KV cache）已经发展出了很多技巧。一般来说：KV cache 越小，generation 越容易在不伤延迟的前提下提升 batch size 与上下文长度，同时也会让系统侧（比如请求缓存）更轻松。忽略质量影响，我们常见到：

**Grouped multi-query attention（GMQA / GQA）：** 减少 KV head 数，让多个 Q head 共享 KV head；极端情况下，所有 Q head 共享一个 KV head。这会按 Q:KV 比例把 KV cache 缩小，相对纯 MHA 代价巨大；并且实证上模型性能对这个变化往往不太敏感。

{% include figure.liquid path="assets/img/gmqa.png" class="img-fluid" %}

这也会有效提高注意力计算的算术强度（见[第 4 部分](../transformers)问题 4）。

**混入一些局部注意力层（local attention）：** 局部注意力把上下文窗口限制在一个较小范围。训练与 prefill 时，这相当于把注意力矩阵 mask 成对角带状（而不是三角形）。于是局部层的 KV cache 最大长度被上限限制；把一些 local 层与 global 层交错，长上下文下 KV cache 的总大小会显著降低。

**跨层共享 KV：** 模型可以学会在某种模式下跨层复用同一份 KV cache。虽然这确实能减小 KV cache 总量、提升 batch/caching/offline storage 等，但共享 KV cache 往往会导致同一份 KV 需要被多次从 HBM 读取，*因此它不一定能缩短 step time*。

{% include figure.liquid path="assets/img/kv-sharing.png" class="img-fluid" caption="
 <b>左：</b>多层纯 global attention。<b>右：</b>一个 global/local 交错并与相邻层共享 KV 的例子。来源：<a href=\"https://research.character.ai/optimizing-inference/?ref=blog.character.ai\">Character.ai 博客</a>。" %}

**量化（quantization）：** 推理通常对参数与 KV 的精度不那么敏感。把参数与 KV cache 量化到 int8/int4/fp8 等，可以同时节省两者的带宽、降低达到算力屋顶线所需的 batch size，并释放内存以支撑更大 batch。并且很多情况下即使训练没做量化，推理也可以 post-training 直接量化。

**Ragged HBM 读取与 Paged Attention：** 上面算账时我们给每条请求都分配了 8k 上下文，但真实请求长度分布非常不均匀，并不总用满最大上下文。因此我们可以用 kernel（例如 Flash Attention 变体）只读取 KV cache 里“非 padding”的部分。

Paged Attention<d-cite key="paged"></d-cite> 则更进一步：用类似操作系统页表的方式存 KV cache，尽量避免 padding。这会增加很多复杂度，但能让每个 batch 只占它真正需要的内存。它是 runtime 优化，与模型结构无关。

{% include figure.liquid path="assets/img/paged-attention.png" class="img-fluid img-small" caption="<b>图：</b> generation 时，一个 token（\"forth\"）会 attend 到多个 KV cache 的 block/page。通过 paging，我们避免加载或存储超过需要的内存。摘自 <a href=\"https://arxiv.org/pdf/2309.06180\">PagedAttention 论文</a>。" %}

<p markdown=1 class="takeaway">**大图景：**综合来看，这些 KV cache 优化可以把 KV cache 大小相比标准 MHA Transformer 缩小一个数量级以上，从而把整体推理成本降低一个数量级。</p>

## 把推理拆到多个加速器上

到目前为止我们一直在“单芯片/单 slice”里手算，并且把“怎么扩到多芯片”当成理所当然。接下来沿着[第 5 部分](../training)的思路，系统看一下可用的推理扩展策略与权衡。和前面一样，我们要分别讨论 prefill 与 generation。

### Prefill（预填充）

从屋顶线角度看，**prefill 与训练几乎一样**：几乎所有相同技术与 tradeoff 都适用——Megatron 模型并行、足够长上下文下的 sequence 分片、流水线，甚至 FSDP 都可以！你只要把 KV 结果保留下来，供后续 generation 使用即可。与训练一样：增加芯片数带来更多 FLOPs/s（可降低 TTFT），但也引入通信开销（可能降低每芯片吞吐）。

**prefill 的一般分片规则：**这里给一套通用规则。为了简单起见，假设我们只对单条序列做 prefill（没有 batch 维）：

1. *模型分片（model sharding）：* 通常先做一定程度的模型并行，直到接近 ICI 受限。按[第 5 部分](../training)的结论：单轴大约在 $F/2200$ 左右（通常 4～8 路分片）。
2. *序列并行（sequence parallelism）：* 再往上，就沿序列维做并行（类似数据并行，只是 shard 在序列维上）。虽然它会在 attention 里引入一些额外通信，但在长上下文下通常不算大。和训练一样，我们可以重叠通信与计算（Megatron 用 collective matmul，attention 用 ring attention）。

<p markdown=1 class="takeaway">**要点：**prefill 阶段，训练里能用的分片基本都能用：先做模型并行直到 ICI 受限，再做序列并行。</p>

### Generation（生成）

generation 比 prefill 麻烦得多：更难攒大 batch（要把很多请求 batch 在一起），延迟目标更严苛。于是我们通常更带宽受限，也更怕通信开销，这会强烈限制可用的分片策略：

1. **FSDP 基本不可行：** generation 时我们常常受限于“从 HBM 把参数与 KV cache 喂进 MXU”。ICI 比 HBM 慢几个数量级，所以我们绝不想把参数/KV 再搬一遍。*我们希望搬的是激活，而不是权重。* 因此类似 FSDP 的做法在 generation 中通常完全不可用。<d-footnote>训练后忘了关掉 FSDP，是一个非常常见且“能把性能打掉一个数量级”的坑。</d-footnote>

2. **没必要做数据并行：** 纯数据并行会复制参数，但并不能让你更快加载参数；反而不如直接多开几份模型副本。<d-footnote>意思是：用多个 server 复制模型，每个用更小 batch。模型级的数据并行严格更差。</d-footnote>

3. **没有序列就没有序列分片：** good luck sequence sharding。

因此，_稠密模型的 generation 基本只剩“各种模型分片的变体”_。和 prefill 一样，最简单的是：做基础模型并行（激活全复制，MLP 权重沿 hidden 维完全分片），直到 4～8 路左右出现 ICI 瓶颈。但 generation 往往是带宽受限，因此我们实际上可以超过这个界限来改善延迟——而吞吐损失并不大！

**关于 generation 的 ICI 上界：** 训练时我们追求算力受限，因此“ICI 上界”通常指 ICI 通信时间超过 FLOPs 时间；但 generation 时如果瓶颈在“HBM 加载参数”，我们可以把模型分得更细，增大并行度而降低延迟（吞吐损失不大，按 tokens/sec/chip 计）。更多模型分片意味着你能用更多 HBM 并行加载权重；此时 FLOPs 并不是瓶颈。<d-footnote>也就是 FLOPs 时间不在关键路径上，我们要担心的是 ICI 时间超过参数加载时间。</d-footnote>我们来估算：模型分片到什么程度会开始卡住？

$$\begin{align*}T_\text{HBM comms} = \frac{2DF}{Y \cdot W_\text{hbm}} && T_\text{ICI comms} = \frac{2BD}{W_\text{ici}}\end{align*}$$

$$T_\text{ICI comms} > T_\text{HBM comms} \rightarrow \frac{W_\text{hbm}}{W_\text{ici}} > \frac{F}{Y \cdot B} \rightarrow Y > F / (B \cdot \beta)$$

其中 $\beta = W_\text{hbm}/W_\text{ici}$，对 TPU v5e/v6e 通常约为 8。比如 $F=16{,}384$、$B=32$ 时，我们理论上可以做到 `16384 / (32 * 8) = 64` 路模型并行，而对吞吐影响很小。前提是 KV cache 也能分成 64 份（这并不容易，下面会讲）。

对注意力层，我们也常把 $W_Q$ 与 $W_O$ 按 heads 做 Megatron 式分片。KV 权重相对很小，很多时候复制它比“超过 $K$ 路再去分片”更划算。

<p markdown=1 class="takeaway">**要点：**generation 阶段基本只能用各种模型并行。我们希望搬激活，而不是 KV cache 或参数（它们更大）。batch 大时按 FLOPs-ICI 上界（$F/\alpha$）做模型并行；batch 小时可以进一步加大模型分片来降延迟（吞吐小幅下降）。当你想分片到超过 KV heads 数时，可以把 KV 也沿 batch 维一起分片。</p>

### KV cache 的分片

**推理里还有一个必须分片的数据结构：KV cache。** 我们几乎总是希望避免复制 KV cache，因为它是注意力延迟的主要来源。常见做法是：先按 head 维做 Megatron 分片，这最多只能做到 $K$ 路。对 KV head 数较小的模型，我们会尽可能把 head 维分满，然后再沿 batch 维继续分片，例如 $\text{KV}[2, B_Z, S, K_Y, H]$。这样 KV cache 就能完全分布式存放。

{% include figure.liquid path="assets/img/esta-figure.png" class="img-fluid" caption="<b>图：</b> 注意力机制对比：(a) 纯模型分片的多头注意力；(b) KV cache 在 batch 维分片的 multi-query 注意力。注意：为了让激活从模型分片切换到 batch 分片以匹配 KV cache，需要额外两次 AllToAll。" %}

这样做的代价是：每一层注意力都要做两次 AllToAll——一次把 Q 激活搬到 batch 分片上以便与 KV cache 对齐，另一次把 batch 分片的注意力输出搬回纯模型分片。

{% details 这里写出完整算法。 %}

下面写出一个同时在 $Y$ 与 $Z$ 上做模型并行的注意力算法。抱歉我同时用 $K$ 表示 key 张量和 KV head 数。令 $M=N/K$。

<div markdown=1 class="algorithm">

1. X[B, D] = ... (上一层的激活，未分片)
2. K[B<sub>Z</sub>, S, K<sub>Y</sub>, H], V[B<sub>Z</sub>, S, K, H] = ... (已有 KV cache，按 batch 分片)
3. Q[B, N<sub>YZ</sub>, H] = X[B, D] \* W<sub>Q</sub>[D, N<sub>YZ</sub>, H]
4. Q[B<sub>Z</sub>, N<sub>Y</sub>, H] = **AllToAll**<sub>Z->B</sub>(Q[B, N<sub>YZ</sub>, H])
5. Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = **Reshape**(Q[B<sub>Z</sub>, N<sub>Y</sub>, H])
6. O[B<sub>Z</sub>, S, K<sub>Y</sub>, M] = Q[B<sub>Z</sub>, K<sub>Y</sub>, M, H] \*<sub>H</sub> K[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
7. O[B<sub>Z</sub>, S, K, M] = **Softmax**<sub>S</sub>(O[B<sub>Z</sub>, S, K<sub>Y</sub>])
8. O[B<sub>Z</sub>, K<sub>Y</sub>, M, H] = O[B<sub>Z</sub>, S, K, M] \*<sub>S</sub> V[B<sub>Z</sub>, S, K<sub>Y</sub>, H]
9. O[B, K<sub>Y</sub>, M<sub>Z</sub>, H] = **AllToAll**<sub>Z->M</sub>(O[B<sub>Z</sub>, K<sub>Y</sub>, M, H])
10. O[B, N<sub>YZ</sub>, H] = **Reshape**(O[B, K<sub>Y</sub>, M<sub>Z</sub>, H])
11. X[B, D] {U<sub>YZ</sub>} = W<sub>O</sub>[N<sub>YZ</sub>, H, D] \*<sub>N,H</sub> O[B, N<sub>YZ</sub>, H]
12. X[B, D] = **AllReduce**(X[B, D] { U<sub>YZ</sub>})

这个算法很复杂，但整体结构你能看出来：新增通信只作用在较小的激活上，因此代价“还行”；换来的回报是我们避免了加载巨大的 KV cache（KV 是 stationary 的）。

</div>

{% enddetails %}

* **序列分片（sequence sharding）：** 当 batch 太小、或上下文很长时，我们也可以对 KV cache 做 sequence 分片。此时需要付出额外 collective 成本来把注意力在各 shard 上累计：先 AllGather Q 激活，再以类似 Flash Attention 的方式累计 KVs。

## 设计一个高效的推理引擎

到目前为止我们讨论的都是：prefill 与 generate 这两个算子分别怎么优化、怎么分片（把它们孤立起来看）。但要真正把它们用好，我们需要设计一个推理引擎：让系统能在延迟/吞吐的 Pareto 前沿上选择一个点，并稳定地“喂饱”这两种算子。

最简单的做法是：先跑一批 prefill，再对这一批请求反复调用 generate 直到全部完成：

{% include figure.liquid path="assets/img/batched-prefill.png" class="img-fluid" caption="<b>图：</b> 最简单的 serving：把请求聚合起来；server 在“跑一批 prefill”与“循环 generate 直到结束”之间交替。" %}

它很容易实现，也是很多代码库最早的推理形态，但缺点很多：

1. **延迟很糟。** prefill 与 generate 的 batch size 被绑死。prefill batch 大时 TTFT 糟糕：必须等所有 prefill 都结束，用户才看到第一个 token；而 generate batch 小时吞吐又很差。
2. **短回复会被长回复拖住。** 一些序列很早就结束，generate 期间会出现很多空 slot，吞吐进一步变差。batch 越大、生成长度越长，这个问题越严重。
3. **prefill 会 padding。** prefill 会 pad 到最长序列，浪费大量计算。有一些办法能避免，但历史上 XLA 很难“真正跳过这些 FLOPs”。batch 越大、prefill 越长，这个浪费越严重。
4. **prefill 与 generate 被迫共用分片策略。** 两者在同一个 slice 上跑，意味着除非你存两份权重，否则它们必须共用拓扑与分片；这通常不利于性能，比如 generate 往往更需要更强的模型分片。

因此这种做法通常只推荐给端侧应用（通常只服务一个用户、且硬件 FLOPs/byte 更低）或模型代码库早期快速迭代（因为实现简单）。

稍好一点的方式是：prefill 用 batch=1（prefill 仍算力受限，但延迟更可控），而 generation 把多个请求 batch 在一起：

{% include figure.liquid path="assets/img/interleaving.png" class="img-fluid" %}

这样可以避免“大 prefill batch 导致的 TTFT 浪费”，同时维持 generation 的高吞吐。我们称它为 **interleaved（交错）**配置：prefill 与 generation step 交错执行。它对吞吐导向的批量生成应用（例如评测）很强：调度器可以在 generation slot 一空出来就立刻优先跑 prefill，从而在很大的 generation batch 下仍保持高利用率。并且因为 prefill 不再与其他请求一起 batch，我们也避免了 padding 到最大长度。

主要缺点是：当 server 在跑一个 prefill 时，其他所有请求的 generation 都会暂停，因为算力资源都被 prefill 吃掉了。用户 A 的 decode 会被用户 B 的 prefill 卡住。虽然 TTFT 变好了，但 token 生成会变得抖动、平均更慢；对许多应用来说这并不是好的体验——其他人的 prefill 会出现在你的关键路径上。

为了解决这个问题，我们把 decode 与 prefill 分离。虽然 Transformer 推理可以在一台 server 上做完，但从延迟角度看，常常更好的是：用两套 TPU/GPU 分别做这两件事。Prefill server 生成 KV cache，通过网络发给 generate server；generate server 把多份 KV cache batch 在一起，为每个请求生成 token。这个模式叫 **disaggregated（解耦式）** serving。

{% include figure.liquid path="assets/img/disaggregation.png" class="img-fluid" %}

它有几个优势：

1. **规模化下的低延迟：** 一个用户的请求不会被另一个用户阻塞（除非 prefill 能力不足）。流程理想情况下是：请求立刻 prefill → 发送到 generation server → 立刻进入 generation buffer。如果并发请求很多，我们可以独立扩容 prefill server 与 generate server，让用户不会在 prefill 队列里等太久。

2. **专门化：** prefill 与 generate 的“延迟最优拓扑/分片策略”往往不同（比如 generate 更需要模型并行，而 prefill 未必）。强行让两者共用同一分片会让两边都吃亏；存两份权重又很占内存。另外，prefill server 不需要长期持有 KV cache（除正在处理的那一份），因此它会释放出大量内存用于历史缓存（下一节）或优化 prefill 延迟。

缺点是：KV cache 需要跨网络搬运。通常这是可接受的，但也进一步强化了“KV cache 越小越好”的动机。

<p markdown=1 class="takeaway">**要点：**对延迟敏感、同时追求高吞吐的 serving，通常需要把 prefill 与 generation 拆到不同 server：prefill 用 batch=1 追求低延迟；generation 把大量并发请求 batch 在一起追求吞吐。</p>

### 连续 batching

上面“短回复被长回复拖住”的问题，会自然引出 **continuous batching（连续 batching）**。我们会分别优化并编译：

* 一个 prefill 函数：支持可变上下文长度，把结果插入一个带“最大 batch size + 最大上下文长度/页数”的 KV buffer。
* 一个 generate 函数：读取 KV cache，对当前活跃请求做一次 generation step。

然后用一个 orchestrator（调度器）把它们串起来：排队请求、按可用 generation slot 调用 prefill/generate、处理历史缓存（下一节）、并把 token 流式输出给用户。

{% include figure.liquid path="assets/img/continuous-batching.gif" class="img-fluid" %}

### 前缀缓存

prefill 很贵且算力受限（留给系统优化的余量更少），因此降低成本最有效的方式之一就是：**少做 prefill**。因为 LLM 是自回归的，["I", "like", "dogs"] 与 ["I", "like", "cats"] 的前两个 token 会产生完全相同的 KV cache。也就是说：如果我们先算完 "I like dogs" 的 cache，再算 "I like cats"，理论上只需要 1/3 的计算量。复用 cache 可以省掉大部分工作。在一些场景里尤其强：

1. **聊天机器人：** 大多数对话是不断 append 的。如果我们把每轮对话的 KV cache 存下来，那么下一轮只需要处理新增 token。
2. **few-shot prompting：** 任何 few-shot prompt 都可以存下来复用。System prompt 通常也有这个性质。

它难就难在内存：KV cache 很大（常是 GB 级），而要让缓存有用，我们必须把它存到“可能会有后续请求到来”的时候。实践中：

* Prefill server 往往有一些闲置 HBM，可用作本地缓存。
* 加速器的 CPU host 往往也有很大内存（例如 8xTPUv5e server 有 128GiB HBM，但 host DRAM 可能有 ~450GiB）。它比 HBM 慢得多（通常太慢，不适合做 generation），但对 cache read 足够快。

落地时常见注意点：

* KV cache 是“本地绑定到处理初次请求的那组 TPU”的，因此需要某种 affinity routing，让后续请求路由到同一副本；这会影响负载均衡。
* KV cache 越小越好：同样内存能放更多 cache，读也更快。
* KV cache 与查找天然适合用树/Trie 来存；淘汰可按 LRU 做。

{% include figure.liquid path="assets/img/prefix-caching-trie.png" class="img-fluid" caption="<b>图：</b> 用 LRU trie 实现 KV 前缀缓存：通过共享前缀避免重复存 KV。来源：<a href=\"https://research.character.ai/optimizing-inference/?ref=blog.character.ai\">Character.ai 博客</a>。" %}

### 看一个实现：JetStream

Google 开源了一个实现上述逻辑的库：[JetStream](https://github.com/google/JetStream)。server 里有一组 “prefill engines” 与 “generate engines”（通常跑在不同 TPU slice 上），由一个 controller 统一编排。Prefill 发生在 “[prefill thread](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L499)”；generation 发生在 “[generate thread](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L629)”。另外还有一个 “[transfer thread](https://github.com/AI-Hypercomputer/JetStream/blob/c0f83127c16d7861cacc560303a28404c6cbb24c/jetstream/core/orchestrator.py#L592)” 负责把 KV cache 从 prefill slice 复制到 generate slice。

JetStream 的 Engine 接口（实现见[这里](https://github.com/google/JetStream/blob/445f1aa8e857d0a09d72618e365daf80723bdf4c/jetstream/engine/engine_api.py#L138)）是任何 LLM 都要实现的通用接口。关键方法包括：

* **prefill：**输入 token，生成 KV cache。
* **insert：**把一份 KV cache 插入到当前 generate 的 KV cache batch 里。
* **generate：**对 batched KV cache 做一次 generation step：每个 batch entry 生成一个 token，并把该 token 的 KV 追加回 decode state。

此外也有一个 PyTorch 版本：[jetstream-pytorch](https://github.com/google/jetstream-pytorch)。

## 练习题

这一节我们虚构一个“基于 LLaMA-2 13B”的新模型。模型参数如下：

| hyperparam         | value  |
| :----------------- | :----- |
| L (num_layers)     | 64     |
| D (d_model)        | 4,096  |
| F (ffw_dimension)  | 16,384 |
| N (num_heads)      | 32     |
| K (num_kv_heads)   | 8      |
| H (qkv_dim)        | 256    |
| V (num_embeddings) | 32,128 |

**问题 1：** 上面模型有多少参数？它的 KV cache 每 token 多大（int8）？*假设输入与输出投影矩阵共享。*

{% details 点此查看答案 %}

**参数量：**

* MLP 参数：$L * D * F * 3$
* Attention 参数：$L * 2 * D * H * (N + K)$
* 词表参数：$D * V$（因为共享输入/输出 embedding）

因此总参数量为 $L * D * (3F + 2H * (N + K)) + D * V$。代入数值：`64 * 4096 * (3*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 18.4e9`，也就是约 184 亿参数。

KV cache（int8）每 token 大小是 $2 * L * K * H$，也就是 `2 * 64 * 8 * 256 = 262kB/token`。

{% enddetails %}

**问题 2：** 假设我们在 TPU v5e 4x4 slice 上部署该模型，并且能把 KV cache 完全分片到这个拓扑上。若全部用 int8，并希望支持 128k 上下文序列，最大 batch size 能到多少？如果把 KV head 数降到 1 呢？

{% details 点此查看答案 %}

KV cache（int8）每 token 大小是 $2 \cdot L \cdot K \cdot H$，即 `262kB`。对 128k 上下文，单条请求的 KV cache 是 `262e3 * 128e3 = 33.5GB`。每颗 TPU v5e 有 16GB HBM（还得放参数），因此最大 batch size 约为 `(16 * 16e9 - 18.4e9) / 33.5e9 = 7`。如果 $K=1$，KV cache 缩小 8 倍，因此 batch size 大约是 56。

{% enddetails %}

**问题 3：** 假设参数在 TPU v5e 4x4 slice 上完全分片，int8 参数从 HBM 加载到 MXU 最少要多久？*这是一个很好的 per-step 延迟下界。*

{% details 点此查看答案 %}

总参数量 18.4B（int8）即 18.4e9 字节。每芯片 HBM 带宽 8.1e11，16 芯片并行加载，时间约为 `18e9 / (8.1e11 * 16) = 1.3ms`（假设能充分利用带宽）。

{% enddetails %}

**问题 4：** 假设我们在 TPU v5e 4x4 slice 上用 int8 FLOPs、int8 参数/激活部署该模型。prefill 与 decode 分别该怎么分片？*提示：也许先回答这几个问题会更顺：*

1. 4x4 的 ICI 拓扑长什么样？
2. 张量并行的屋顶线界限是什么？
3. KV cache 能怎么分片？

在这种分片下，generation 的 per-step 延迟大概是多少？

**问题 5：** 假设上面模型其实是 MoE。MoE 可以理解为：每层有 E 份 FFW block，token 会路由到其中 k 份；这 k 份输出取平均得到最终输出。取 `E=16`、`k=2`：

1. 总参数量与 activated 参数量分别是多少？（activated 指任意一个 token 实际用到的参数量）
2. 在 TPU v5e 上要多少 token batch 才能 FLOPs 受限？
3. KV cache 每 token 多大？
4. 前向处理 T 个 token 需要多少 FLOPs？

{% details 点此查看答案 %}

（1）MoE 下每个 MLP block 现在有 $3 * E * D * F$ 参数，相比稠密版增加 $E$ 倍。因此总参数量为 $L * D * (3EF + 2H * (N + K)) + D * V$，代入得 `64 * 4096 * (3*16*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 212e9`，约 2120 亿参数（增大约 12 倍）。activated 参数量把 $E$ 换成 $k$：`64 * 4096 * (3*2*16384 + 2 * 256 * (32 + 8)) + 4096 * 32128 = 31.2e9`，只比稠密版增大不到 2 倍。

（2）因为参数增加了 $E$ 倍但 FLOPs 只增加了 $k$ 倍，HBM 屋顶线（算术强度门槛）会按 $E/k$ 增大。因此 TPU v5e 上大约需要 `240 * (16 / 2) = 1920` token。

（3）KV cache 大小不变：MoE 不改变注意力结构。

（4）仍然是 $2 \cdot \text{activated params} \cdot T$，即 $2 * \text{31.2e9} * T$。

{% enddetails %}

**问题 6：** MoE 还可以做 “expert sharding”：把专家沿 mesh 的某条轴分片。用我们的记法，第一张 FFW 权重形状是 `[E, D, F]`，我们分片为 [E<sub>Z</sub>, D<sub>X</sub>, F<sub>Y</sub>]，其中 `X` 在训练里才会用作 FSDP 轴。假设我们想在 TPU v5e 上做推理：

1. 在 TPU v5e 8x16 slice 上，取 Y=8、Z=16，上面模型的 HBM 权重加载时间是多少？每颗 TPU 还剩多少空余 HBM？
2. 这模型最小能塞进多小的 slice？

**问题 7（2D 模型分片）：** 这里推导 [ESTI 论文](https://arxiv.org/pdf/2211.05102)里所谓的 2D weight-stationary 分片。我们在附录 B 里简单提过，但建议你先做这题再看。2D weight-stationary 的核心想法是：权重同时沿 $D$ 与 $F$ 两轴分片，让每个权重块尽量接近方阵，从而减少通信并让规模能再往上撑一点。

2D weight-stationary 的算法如下：

<div markdown=1 class="algorithm">

1.  In[B, D<sub>X</sub>] = **AllGather**<sub>YZ</sub>(In[B, D<sub>XYZ</sub>])
2.  Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>} = In[B, D<sub>X</sub>] \*<sub>D</sub> W<sub>in</sub>[D<sub>X</sub>, F<sub>YZ</sub>]
3.  Tmp[B, F<sub>YZ</sub>] = **AllReduce**<sub>X</sub>(Tmp[B, F<sub>YZ</sub>] {U<sub>X</sub>})
4.  Out[B, D<sub>X</sub>] {U<sub>YZ</sub>} = Tmp[B, F<sub>YZ</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>YZ</sub>, D<sub>X</sub>]
5.  Out[B, D<sub>XYZ</sub>] = **ReduceScatter**<sub>YZ</sub>(Out[B, D<sub>X</sub>] {U<sub>YZ</sub>})
</div>

你的目标是推导这套算法的 $T_\text{math}$ 与 $T_\text{comms}$，并找出它在什么条件下会优于传统的 3D 模型分片。

{% details 点此查看答案 %}

我们推导 $T_\text{math}$ 与 $T_\text{comms}$。所有 FLOPs 都完全分片，因此 $T_\text{math}=4BDF/(N\cdot C)$；通信项为：

$$\begin{align*}
T_\text{2D comms} = \frac{2BD}{2X \cdot W_\text{ici}} + \frac{4BF}{YZ \cdot W_\text{ici}} + \frac{2BD}{2X \cdot W_\text{ici}} = \frac{2BD}{X \cdot W_\text{ici}} + \frac{4BF}{YZ \cdot W_\text{ici}}
\end{align*}$$

注意：AllReduce 是 AllGather 的 2 倍成本；并且我们按每个操作跨了多少条轴来缩放通信。假设我们可以自由选择拓扑，并取 $F=4D$（LLaMA-2 典型设置），通过一些简单微积分可以得到最优值：$X=\sqrt{N/8}$，$YZ=\sqrt{8N}$，于是总通信为：

$$T_\text{2D comms} = \frac{2B}{W_\text{ici}} \left(\frac{D}{X} + \frac{8D}{YZ}\right) = \frac{\sqrt{128} BD}{\sqrt{N} \cdot W_\text{ici}} \approx \frac{11.3 BD}{\sqrt{N} \cdot W_\text{ici}}$$

而常规 1D 模型并行的通信是 $T_\text{model parallel comms}=4BD/(3\cdot W_\text{ici})$。我们比较两者：

$$\begin{align*}
T_\text{model parallel comms} > T_\text{2D comms} \iff \frac{4BD}{3 \cdot W_\text{ici}} > \frac{\sqrt{128} BD}{\sqrt{N} \cdot W_\text{ici}} \\
\iff N > 128 \cdot \left(\frac{3}{4}\right)^2 = 81
\end{align*}$$

对一般 $F$，可得：

$$N > 32 \cdot \left(\frac{F}{D}\right) \cdot \left(\frac{3}{4}\right)^2$$

因此当芯片数超过 81 时，这个 2D 方案更好。这个结果有点反直觉：历史上我们常觉得 ~20 路张量并行附近就会 ICI 受限；但这里即便我们通信受限，总通信仍会随总芯片数增长而下降！这意味着：你仍然可以继续加芯片、加 batch、加参数规模，并看到延迟进一步降低。

{% enddetails %}

<h3 markdown=1 class="next-section">第 7 部分就到这里！第 8 部分会具体看看如何在 TPU 上部署 LLaMA 3，[点这里](../applied-inference)。</h3>

## 附录

### 附录 A：batch size > 240 这条规则有多真？

我们上面给出的简单规则是：batch size 必须大于 240 token 才算力受限。它大体正确，但忽略了 TPU 的一个能力：当其他算子没有用满 HBM 时，TPU/编译器可能会预取权重（例如做跨设备通信时）。

下面是一个小 Transformer 的实测：d<sub>model</sub>=8192、d<sub>ff</sub>=32768、每层只有 2 次 matmul。数据来自[这个 Colab](https://colab.sandbox.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)。你会看到：step time 在 batch 240 之前增长很慢，之后才近似线性增长。

{% include figure.liquid path="assets/img/batch-scaling-latency.png" class="img-fluid img-small" %}

下面是实际吞吐（tokens/us），更直观：由于这层大约 6 亿参数且 4 路分片，我们预期最小延迟约为 365us。

{% include figure.liquid path="assets/img/batch-scaling-throughput.png" class="img-fluid img-small" %}

至少在这个模型里，吞吐确实会提升到每个 data-parallel shard 的 BS≈240 左右。

### 附录 B：2D Weight Stationary 分片

当拓扑继续变大，如果我们能用更高维 mesh（TPU 就是），就可以通过引入第二条分片轴把方案进一步优化：这叫 “**2D Weight Sharding**”，我们也称 “**2D Weight Stationary**”。[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102) 里有更完整的描述。

Megatron 只在隐藏维 $$F$$ 上分片。当芯片数用 1D 分片变得很大时，$$F$$ 会显著小于 $$E$$（也就是 $$d_\text{model}$$）。这意味着：在较大 batch 下，如果在 MLP 第一层之后沿 hidden 维做一部分 collectives，可能更经济。

{% include figure.liquid path="assets/img/2d-weight-stationary.png" class="img-fluid img-small" %}

图里展示了：

1. 1D weight-stationary（纯 Megatron）：AllGather 之后激活完全复制，权重在隐藏维 F 上完全分片。
2. 2D weight-stationary：权重在隐藏维 F 与 reduction 维 E 上都分片，激活在 E 维上分片。第一层前在 (yz) 轴上 AllGather，随后在 (x) 轴上 ReduceScatter。

对注意力层来说，小规模芯片数下 Megatron 分片也比较简单；但 Megatron 是沿 $$n_\text{heads}$$ 维做的，这会限制可分片的路数。若把 2D 分片方案改到注意力上（不分 hidden 维，改分 $$n_\text{heads}$$），就能继续往上扩展。

### 附录 C：延迟受限的通信

回顾一下：在[第 3 部分](../sharding)我们推导了：在 1D ring 上、X 颗芯片、全双工带宽 WICI、延迟 Tmin，把一个大小为 B 的张量做 AllGather 的时间为：

$$T_{total} = \max\left(\frac{T_{min} \cdot |X|}{2}, \frac{B}{W_{ICI}}\right)$$

当 B 很大时，墙钟时间相对稳定，因为加芯片会同时增加需要搬的数据量，也会增加总带宽。

{% include figure.liquid path="assets/img/all-gather.gif" class="img-fluid" %}

但在“低延迟优化的推理”里，激活通信的数据量往往很小，因此常常被延迟项卡住（尤其是小 batch）。可视化延迟的一个简单办法是：数 hop 数——要多少 hop 才能完成。

在 TPU 上，如果通信的“数据量相关部分”小于每 hop 1us，我们就可能被 collective 的固定派发开销卡住。单向 ICI 带宽 `4.5e10` 下，若 $$(\text{bytes}/n_\text{shards})/4.5e10 < 1e-6$$ 就会延迟受限。以 8 路 Megatron 分片为例：`buffer_size < 360kB` 时延迟受限。**这在推理里其实并不算小：**例如 `BS=16`、`D=8192`、int8 激活时，激活大小 `16*8192=131kB`，已经是延迟受限了。

<p markdown=1 class="takeaway">**要点：**通信在 $$\text{total bytes} < W_{ICI} \times 1e-6$$ 时会变成延迟受限。比如做 $$Y$$ 路模型并行时，int8 下当 $$Y > BD/45{,}000$$ 就会被延迟卡住。</p>

这和计算屋顶线有一个有趣的类比：我们都在付出一些“小操作的固定成本”（通信是延迟，matmul 是内存带宽/派发），并在小规模下被它们卡住。

### 附录 D：推测采样（Speculative Sampling）

当我们*真的*非常在意端到端延迟时，还有一个额外技巧：推测采样（speculative sampling）<d-cite key="spec1"></d-cite><d-cite key="spec2"></d-cite>。回顾一下：通常我们用大模型逐 token 生成：

{% include figure.liquid path="assets/img/spec-sampling1.png" class="img-fluid" %}

推测采样的思路是：先用一个更小、更便宜的模型先生成一些 token，再用大模型检查并纠正。用 *greedy decoding* 最容易理解：

{% include figure.liquid path="assets/img/spec-sampling2.png" class="img-fluid" %}

1. 用一个小模型做 greedy 采样。理想情况是它通过蒸馏等方式拟合大模型，但也可以更简单（比如 n-gram 或基于语料的匹配）。
2. 生成 K 个 token 后，用大模型一次性计算“到目前为止所有 token”的下一 token logits。
3. 因为是 greedy，我们只需检查：小模型给出的 token 是否在大模型下概率最大。若某个 token 错了，就取最长正确前缀，把第一个错误 token 替换成正确 token，然后回到 (1)；若全部正确，则还可以用最后一步 logits 额外采样一个 token 再回到 (1)。

**为什么能降低延迟？** 这个方案本质上仍需要“大模型每个 token 一次前向”等价的 FLOPs，但因为我们把多个 token batch 在一次前向里一起算，就能利用“我们并没有算力受限”的事实，从硬件里榨出更多 token。于是我们可以“在一次 step 里多拿几个 token”，等效降低每 token 延迟。

平均来看，每个接受的 token 会更贵（有些会被拒绝、还要跑 draft 模型），但我们能更充分利用硬件，而小模型很便宜，于是总体仍可能更划算。并且我们还能跨多个 step 共享 KV cache 的加载，因此 **推测解码在长上下文下也可能提升吞吐**。因为所有 token 都被大模型验证过，采样分布并不会改变（当然非 greedy 下轨迹会不同）。

传统推测解码通常要求存在一个“小模型”，且它的采样分布要接近目标模型（比如用 LLaMA-2 2B 给 LLaMA-2 70B 做 draft），但这种小模型并不总存在；即使存在，如果接受率低，小模型也可能不够便宜。另一种做法是：把 drafter 直接嵌进大模型里，比如在靠后的某层加一个专门的 drafter head<d-cite key="eagle"></d-cite><d-cite key="medusa"></d-cite><d-cite key="DeepSeek3"></d-cite>。因为这个 head 与主模型共享大部分参数，它跑起来更快，也更贴近主模型分布。

对常规自回归采样来说，token/s 与 step time 等价；我们仍受制于本节前面推导的理论最小 step time（按算术强度估计）。实际上，推测采样的 step 往往比普通自回归更慢，但因为平均每 step 能拿到 >1 个 token，因此 tokens/s 可以更好。

{% include figure.liquid path="assets/img/spec-sampling3.png" class="img-fluid" caption="<b>图：</b> Chinchilla（70B）+ 4B drafter 时，不同任务下的 per-step 延迟与推测成功率。对 XSum（自然语言数据集），理想推测长度约为 3～4 token；HumanEval（代码数据集）更可预测，因此更激进的推测也能带来收益。" %}

**非 greedy 解码时怎么办？** 会更复杂一些，本质上是一个受 Metropolis-Hastings 启发的算法：我们从 logits 得到 $$P_{\text{draft model}}(\text{chosen token})$$ 与 $$P_{\text{target model}}(\text{chosen token})$$，当两者比值小于某个阈值时，以一定概率拒绝该 token。

这 [两](https://arxiv.org/abs/2211.17192) [篇](https://arxiv.org/abs/2302.01318)论文几乎同时推导出了该算法，并给出了很好的实践例子。

<p markdown=1 class="takeaway">**要点：**推测采样是又一个“用吞吐换每 token 延迟”的强力旋钮。但当 batch size 受限（例如硬件规模小或 KV cache 太大）时，它甚至可能是 win-win。</p>
