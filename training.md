---
layout: distill
title: "训练时如何并行化 Transformer"
# permalink: /main/
description: "这一节讨论 LLM 训练里最常见的四种并行方案：数据并行、全分片数据并行（FSDP/ZeRO）、张量并行，以及流水线并行。我们会分别推导它们的通信开销，并算出什么时候会被通信卡住。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 5

previous_section_url: "../transformers"
previous_section_name: "第 4 部分：Transformer 数学"

next_section_url: ../applied-training
next_section_name: "第 6 部分：训练 LLaMA 3"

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
  - name: "我们说的「扩展」是什么意思？"
  - subsections:
    - name: "数据并行"
    - name: "全分片数据并行（FSDP）"
    - name: "张量并行"
    - name: "FSDP 与张量并行的组合"
    - name: "流水线并行"
    - name: "跨 Pod 扩展"
  - name: "在 TPU 上训练 LLM 的要点"
  - name: "练习题"
  - name: "附录"
  - subsections:
    - name: "附录 A：推导反向传播的通信量"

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

## 我们说的「扩展」是什么意思？

“模型扩展（model scaling）”的目标，是让我们在训练或推理时能用更多芯片，并且吞吐能近似按比例线性提升（这叫 *strong scaling / 强扩展*）。单卡上的性能取决于内存带宽与 FLOPs 的权衡；而集群层面的性能，关键在于能否把“跨芯片通信”用足够的 FLOPs 掩盖掉（通信与计算重叠）。这并不容易：芯片越多，通信负担越重，同时每个设备上可用于“遮住通信”的计算量反而变少。正如我们在[第 3 部分](../sharding)看到的：分片矩阵乘法经常需要昂贵的 AllGather 或 ReduceScatter，它们会让 TPU 被迫等通信、做不了有效工作。本节要回答的问题就是：这些通信什么时候会*贵到不可接受*？

这一节我们讨论四种常见并行：纯 **数据并行**、**全分片数据并行**（FSDP / ZeRO 分片）、**张量并行**（也叫模型并行），以及（简单提一下）**流水线并行**。对每种方案，我们都会推导它带来的通信成本，并给出什么时候通信会开始卡住算力。<d-footnote>我们主要关注“通信上界”：内存容量当然也重要，但在预训练阶段，我们通常会用 rematerialization（activation checkpointing）并且用很多芯片，因此容量约束往往不是最直接的瓶颈。另外，本节不讨论 MoE 的专家并行（expert parallelism），它会显著扩展设计空间；我们只讨论稠密 Transformer 这个基础情形。</d-footnote>本节你可以把注意力放在跨芯片通信上：只要单芯片 batch 足够大，HBM→MXU 的搬运通常已经和计算重叠了。

为了让推导更简洁，我们统一用下面的符号：

| 记号 | 含义（模型参数）                                               |
| :--- | :------------------------------------------------------------- |
| D    | **d**<sub>model</sub>（隐藏维度/残差流维度）                    |
| F    | **d**<sub>ff</sub>（前馈网络维度）                              |
| B    | Batch 维（batch 中 token 总数；全局，不是 per-device）          |
| T    | 序列长度                                                       |
| L    | 模型层数                                                       |

| 记号 | 含义（硬件特性）                                                                                     |
| :--- | :--------------------------------------------------------------------------------------------------- |
| C    | 单芯片 FLOPs/s                                                                                       |
| W    | 网络带宽（双向，常带下标，例如 $W_{\text{ici}}$ 或 $W_{\text{dcn}}$）                                |
| X    | mesh 轴 X 上的芯片数                                                                                 |
| Y    | 另一条 mesh 轴（记为 Y）上的芯片数                                                                   |
| Z    | 第三条 mesh 轴（记为 Z）上的芯片数                                                                   |

为简单起见，**我们把 Transformer 近似成一串 MLP block**——对大模型来说，attention 的 FLOPs 占比相对较小（第 4 部分已经推过）。我们也先忽略 gating matmul，把每一层简化为下面这种结构：

{% include figure.liquid path="assets/img/transformer-layer.png" class="img-fluid" caption="<b>图：</b> 一个简化的 Transformer layer。我们把每个 FFW block 看作两张矩阵：<b>W<sub>in</sub></b>：<code>bf16[D, F]</code>（上投影）以及 <b>W<sub>out</sub></b>：<code>bf16[F, D]</code>（下投影）；输入为 <b>In</b>：<code>bf16[B, D]</code>。" %}

{% details 这里给出一个“不加任何并行”的简化 Transformer 算法，供后面对比。 %}

<div markdown=1 class="algorithm">

**前向（Forward pass）：** 需要计算 Loss[B]

1.  Tmp[B, F] = In[B, D] *<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B, D] = Tmp[B, F] *<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B] = ...

**反向（Backward pass）：** 需要计算 dW<sub>out</sub>[F, D]、dW<sub>in</sub>[D, F]

1.  dOut[B, D] = ...
2.  dW<sub>out</sub>[F, D] = Tmp[B, F] *<sub>B</sub> dOut[B, D]
3.  dTmp[B, F] = dOut[B, D] *<sub>D</sub> W<sub>out</sub>[F, D]
4.  dW<sub>in</sub>[D, F] = In[B, D] *<sub>B</sub> dTmp[B, F]
5.  dIn[B, D] = dTmp[B, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前面层使用*)

</div>

我们给出这个版本，作为后面“加了通信”的算法对照。

{% enddetails %}

下面是我们要讨论的 4 种并行方案。你可以把每种方案理解为：上图里 **In / W<sub>in</sub> / W<sub>out</sub> / Out** 各自采用了某种分片方式。

**1）数据并行（Data parallelism）：** *激活沿 batch 分片；参数与优化器状态在每个设备上复制。通信只发生在反向（梯度同步）。*

$$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

**2）全分片数据并行（FSDP / ZeRO-3）：** *激活沿 batch 分片（与纯数据并行相同）；参数沿同一 mesh 轴分片，并在前向“用到前再 AllGather”。优化器状态也沿 batch 分片，从而减少重复内存。*

$$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

**3）张量并行（Tensor parallelism，也叫 Megatron 分片/模型并行）：** *激活沿 D（$d_\text{model}$）分片，参数沿 F（$d_{ff}$）分片。每个 block 前后分别 AllGather 与 ReduceScatter 激活；可与 FSDP 组合。*

$$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$

**4）流水线并行（Pipeline parallelism）：** *权重沿 layer 维分片；激活做 microbatch，在 layer 方向“滚动”推进。阶段间通信很少（基本只是在一跳里搬激活）。为了表达方便，我们滥用一下记号：*

$$\text{In}[L_Z, B, D][i] \cdot_D W_\text{in}[L_Z, D, F][i] \cdot_F W_\text{out}[L_Z, F, D][i] \rightarrow \text{Out}[L_Z, B, D][i]$$

### 数据并行

**记号：** $$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

当模型能放进单卡，并且哪怕一个很小的 batch（>240 token，保证算力受限）也能跑起来时，**你几乎总应该优先用最简单的数据并行**。纯数据并行把激活沿 batch 维拆到任意多 TPU 上，只要 TPU 数不超过 batch size。前向完全不需要通信；但每一步训练结束时，**每个 TPU 都要对本地梯度做一次 AllReduce，同步后才能更新参数**。

{% include figure.liquid path="assets/img/data-parallelism.png" class="img-fluid" caption="<b>图：</b> 纯数据并行（前向）的示意图：激活（左）沿 batch 维完全分片，权重完全复制，因此每颗 TPU 都有一份相同权重拷贝。这样权重总内存增加了 N 倍，但前向不需要通信。" %}

{% details 这里给出前向与反向的完整算法。为简洁起见，我们把 dL/dOut 记作 dOut。 %}

<div markdown=1 class="algorithm">

**纯数据并行算法：**

**前向（Forward pass）：** 需要计算 Loss[B<sub>X</sub>]

1.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F]
2.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
3.  Loss[B<sub>X</sub>] = ...

**反向（Backward pass）：** 需要计算 dW<sub>out</sub>[F, D]、dW<sub>in</sub>[D, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D] = **AllReduce**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径，可异步做*)
4.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D]
5.  dW<sub>in</sub>[D, F] {U<sub>X</sub>} = In[B<sub>X</sub>, D] \*<sub>B</sub> dTmp[B<sub>X</sub>, F]
6.  dW<sub>in</sub>[D, F] = **AllReduce**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) (*不在关键路径，可异步做*)
7.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前面层使用*)

</div>

我们忽略 loss 的细节，并把 $\text{Tmp}=W_\text{in}\cdot \text{In}$ 作为简写。注意：虽然最终 loss 是 **AllReduce**(Loss[B<sub>X</sub>]) 的平均，但真正必须做 AllReduce 的是权重梯度的平均，出现在反向里。

{% enddetails %}

注意前向完全没有通信——**通信都在反向**！而且反向还有个很好的性质：AllReduce 不在“关键路径”上，也就是说你可以在方便的时候做，不会阻塞后续算子。即便整体通信量仍可能超过计算量而成为瓶颈，但从实现角度它更宽容。后面你会看到：模型并行/张量并行就没这么好伺候。

**为什么要这么做？** 纯数据并行把激活沿 batch 分片，能显著降低激活内存压力，使得你只要有更多芯片就能几乎任意增大 batch size。训练时激活往往是内存大头，这非常有用。

**为什么不总这么做？** 纯数据并行并不能减少模型参数与优化器状态的内存压力，因此对大规模“有意思的模型”通常不够用：参数 + 优化器状态往往根本塞不进单卡。给个量级直觉：如果参数用 bf16，优化器状态用 fp32 的 Adam<d-footnote>Adam 需要存参数本身、一阶动量、二阶动量。参数是 bfloat16（2 字节），优化器状态是 float32（两份，各 4 字节），因此总计每个参数 `2 + 8 = 10` 字节。</d-footnote>，那么单卡最多能容纳的参数量大致是 $$\text{TPU memory}/10$$。例如 TPU v5p 单芯片 96GB HBM，如果只用纯数据并行，大约只能装下 9B 参数。

<p markdown=1 class="takeaway">**要点：**在 Adam + 纯数据并行下，可训练的最大模型规模约为 $$\text{num_params} = \text{HBM per device} / 10$$。对 TPU v5p 约为 9B 参数。<d-footnote>这里还没算 activation checkpoint，因此实际并不“够用”。这只是 batch=1 token 时的绝对下界。</d-footnote></p>

*想训练真实大模型，至少需要把参数或优化器状态也部分分片。*

**什么时候会被通信卡住？** 如上所示，每层有两次 AllReduce（分别对应 $W_\text{in}$ 与 $W_\text{out}$ 的梯度），每次大小都是 $$2DF$$（bf16 权重）。数据并行什么时候会变成通信受限？

按上表记号：令 $C$ 为单芯片 FLOPs，$W_{\text{ici}}$ 为 **双向** 网络带宽，$X$ 为 batch 被分成的份数（也就是 data parallel 的 shard 数）<d-footnote>这里默认是在 ICI mesh 上做 DP，因此相关带宽是 $W_\text{ici}$。</d-footnote>。我们计算 matmul 时间 $$T_\text{math}$$ 与通信时间 $$T_\text{comms}$$。由于前向无需通信，只需分析反向即可。

*通信时间：* 在前面章节我们知道：1D mesh 上做 AllReduce 的时间只与被 AllReduce 的总字节数以及 ICI 带宽 $W_\text{ici}$ 有关；具体是 $2 \cdot \text{total bytes}/W_\text{ici}$。每层我们需要对 $W_\text{in}$ 与 $W_\text{out}$ 各做一次 AllReduce，因此是 2 次 AllReduce。每次 AllReduce 的对象都是权重矩阵：$DF$ 个参数，也就是 $2DF$ 字节。合起来，每层 AllReduce 的总时间为：

$$\begin{align}
T_\text{comms} &= \frac{2 \cdot 2 \cdot 2 \cdot D \cdot F}{W_\text{ici}}. \\
\end{align}$$

*matmul 时间：* 每层前向有 2 次 matmul，反向有 4 次 matmul；每次需要 $2(B/X)DF$ FLOPs。因此单层反向的计算时间是：

$$\begin{align}
T_\text{math} &= \frac{2 \cdot 2 \cdot 2 \cdot B \cdot D \cdot F}{X \cdot C} \\
\end{align}$$

由于我们假设能重叠，单层总时间近似是两者取最大：

$$\begin{aligned}
T &\approx \max(\frac{8 \cdot B \cdot D \cdot F}{X \cdot C}, \frac{8 \cdot D \cdot F}{W_\text{ici}}) \\
T &\approx 8 \cdot D \cdot F \cdot \max(\frac{B}{X \cdot C}, \frac{1}{W_\text{ici}})
\end{aligned}$$

当 $$T_\text{math}/T_\text{comms} > 1$$ 时为算力受限，也就是

$$\begin{align}
\frac{B}{X} > \frac{C}{W_\text{ici}}.
\end{align}$$

结论是：要让数据并行保持算力受限，需要每设备 batch size $$B/X$$ 大于 ICI 的“算术强度” $C/W_\text{ici}$。这来自一个根本事实：计算时间随 per-device batch 线性增长，而通信时间与 batch 无关（因为通信的是权重/梯度）。你也能看到它和单卡的算力受限规则 $B>240$ 很像：本质都是“计算随 batch 变大，搬运不随 batch 变大”。

代入真实数字：TPU v5p 上 `C=4.6e14`，1D ICI 数据并行时 `W=2 * 9e10`，所以 **每芯片 batch size 至少要 2,550 才不会通信受限**。如果把 TPU v5p pod 的三条轴都用于纯数据并行，就相当于把带宽放大 3 倍；这时每 TPU 只需要 BS=850，即整 pod（8960 芯片）每 batch 需要 7.6M token。**这说明：纯数据并行其实挺难被通信卡住！**

<p markdown=1 class="takeaway">**补充（context/sequence 并行）：**本节里 $B$ 一律指 token 维度上的总 batch size。那 batch 明明由很多条序列组成，这样算合理吗？对 MLP 来说，**token 就是 token**：它来自同一条序列还是不同序列并不重要。所以你基本可以在 batch 维和 sequence 维上都做数据并行：这常被叫做 context parallelism / sequence parallelism，但你可以把它当成“另一种数据并行”。attention 比 MLP 麻烦一些，因为它有跨序列的计算；不过可以通过在 attention 时 gather KVs 或 Q，并仔细重叠 FLOPs 与通信来处理（典型做法叫 “ring attention”）。本节我们会忽略 sequence 维，默认你能做某种 batch 或 sequence 并行。</p>

**关于多条 mesh 轴：** 我们简单说明“用多条轴”会如何影响带宽。当某个并行策略跨了多个 mesh 轴，就能获得更大的总带宽。

* **定义：** $M_X$（$M_Y$、$M_Z$ 等）表示某个并行策略跨了多少条硬件 mesh 轴。
* **影响（带宽受限时）：** 用 $M$ 条轴会带来约 $M$ 倍的总链路带宽，因此 collective 时间大致按 $\propto 1/M_X$ 缩小。

### 全分片数据并行（FSDP）

**记号：** $$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$

全分片数据并行（常叫 FSDP 或 ZeRO-sharding<d-cite key="zero"></d-cite>）把模型的优化器状态与权重分到 data-parallel 的 shards 上，并在需要时高效地 gather/scatter。**相比纯数据并行，FSDP 能大幅减少每设备内存占用，并减少反向 FLOPs，额外开销很小。**

{% include figure.liquid path="assets/img/fsdp.png" class="img-fluid" caption="<b>图：</b> FSDP 把 W<sub>in</sub> 的缩并维度与 W<sub>out</sub> 的输出维度沿 data 维分片。这能省内存，但（由第 3 部分可知）在做 matmul 前必须先把 W 的权重 gather 起来。注意激活（左）<i>并没有在缩并维度上分片</i>，这正是必须 gather 的原因。<b>权重对应的优化器状态也会沿缩并维度分片。</b>" %}

你应该还记得（见[第 3 部分](../sharding)）：AllReduce 可以分解为 AllGather + ReduceScatter。于是相比标准数据并行里“把梯度全量 AllReduce”，我们可以把权重与优化器状态分片到各芯片；前向每层按需 AllGather 权重；反向对权重做 ReduceScatter。总体通信量与 AllReduce 等价，不会更贵。

{% details 这里给出 FSDP 的完整算法。 %}

<div markdown=1 class="algorithm">

**全分片数据并行（FSDP）：**

**前向（Forward pass）：** 需要计算 Loss[B<sub>X</sub>]

1.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*不在关键路径，可以在上一层计算期间做*)
2.  Tmp[B<sub>X</sub>, F] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F] (*此后可丢弃 W<sub>in</sub>[D, F]*)
3.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*不在关键路径，可以在上一层计算期间做*)
4.  Out[B<sub>X</sub>, D] = Tmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>out</sub>[F, D]
5.  Loss[B<sub>X</sub>] = ...

**反向（Backward pass）：** 需要计算 dW<sub>out</sub>[F, D<sub>X</sub>]、dW<sub>in</sub>[D<sub>X</sub>, F]

1.  dOut[B<sub>X</sub>, D] = ...
2.  dW<sub>out</sub>[F, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
3.  dW<sub>out</sub>[F, D<sub>X</sub>] = **ReduceScatter**(dW<sub>out</sub>[F, D] {U<sub>X</sub>}) (*不在关键路径，可异步做*)
4.  W<sub>out</sub>[F, D] = **AllGather**(W<sub>out</sub>[F, D<sub>X</sub>]) (*可以提前做*)
5.  dTmp[B<sub>X</sub>, F] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F, D] *(此处可丢弃 W<sub>out</sub>[F, D])*
6.  dW<sub>in</sub>[D,F] {U<sub>X</sub>} = dTmp[B<sub>X</sub>, F] \*<sub>B</sub> In[B<sub>X</sub>, D]
7.  dW<sub>in</sub>[D<sub>X</sub>, F] = **ReduceScatter**(dW<sub>in</sub>[D, F] {U<sub>X</sub>}) *(不在关键路径，可异步做)*
8.  W<sub>in</sub>[D, F] = **AllGather**(W<sub>in</sub>[D<sub>X</sub>, F]) (*可以提前做*)
9.  dIn[B<sub>X</sub>, D] = dTmp[B<sub>X</sub>, F] \*<sub>F</sub> W<sub>in</sub>[D, F] (*供前面层使用；此处可丢弃 W<sub>in</sub>[D, F]*) 

</div>

{% enddetails %}

它也常被称为 “ZeRO 分片”（Zero Redundancy Optimizer）：因为我们不做不必要的计算，也不存冗余状态。ZeRO-{1,2,3} 通常分别表示以这种方式分片优化器状态、梯度、权重。由于它们的通信成本相同<d-footnote>严格说，FSDP 相比纯 DP 确实把一部分通信放进了前向；但它与反向的 FLOPs/通信比例相同，因此不会改变“通信屋顶线”的结论。关键点是：ZeRO-3 把反向里的 AllReduce 变成 AllGather + ReduceScatter，而这两者的总通信量等价。</d-footnote>，我们基本总可以直接做 ZeRO-3：把参数、梯度、优化器状态都分片到设备上。

**为什么要做？** 标准数据并行有大量重复工作：每个 TPU 都对完整梯度做 AllReduce，然后各自更新一份完整优化器状态（所有 TPU 做同样工作），再更新一份完整参数（仍然重复）。而做 ZeRO 分片（对梯度/优化器状态分片）后，你可以用 ReduceScatter 替代 AllReduce，只更新自己那一份优化器状态与参数；需要用到权重时再 AllGather。

**什么时候会被通信卡住？** FSDP 的 FLOPs 与通信比例与纯数据并行完全相同：因为反向里的每次 AllReduce 都变成了一次 AllGather + ReduceScatter，而 AllReduce 本来也就是这两者的组合（每个占一半成本）。我们用前向来建模即可（前向与反向的 FLOPs/通信比例一致）：

$$\begin{aligned}
T_\text{math} &= \frac{2 \cdot 2 \cdot B \cdot D \cdot F}{X \cdot C} \\
T_\text{comms} &= \frac{2 \cdot 2 \cdot D \cdot F}{W_\text{ici}} \\
T &\approx \max\left(\frac{4 \cdot B \cdot D \cdot F}{X \cdot C}, \frac{4 \cdot D \cdot F}{W_\text{ici}}\right) \\
T &\approx 4 \cdot D \cdot F \cdot \max\left(\frac{B}{X \cdot C}, \frac{1}{W_\text{ici}}\right)
\end{aligned}$$

因此和纯数据并行一样：当 $$B/X > C/W_\text{ici}$$（每设备 batch 大于 ICI 算术强度）时算力受限。对 TPU v5p，$C/W_{ici}=2550$（`4.59e14 / 1.8e11 = 2550`）。这对我们是个好消息：只要你的 per-device batch 足够大，让纯数据并行处于算力受限，那么你就可以**直接升级到 FSDP**，在不掉出算力受限区间的同时节省大量参数与优化器内存！虽然前向增加了通信，但它通常能与前向 FLOPs 重叠，因此影响不大。

<p markdown=1 class="takeaway">**要点：**在 TPU v5 上，FSDP 与纯数据并行都会在 “每设备 batch 小于 $2550/M_X$” 时变成带宽受限，其中 $M_X$ 为使用的 mesh 轴数。</p>

举个例子：DeepSeek-V2（少数公开训练 batch size 的强模型之一）用的 batch size 约为 40M token。**这意味着在撞上带宽上限之前，你大概能扩到 47,000 颗芯片，也就是约 5 个 TPU v5 pod。**

再比如 LLaMA-3 70B，训练总 FLOPs 约为 `6.3e24 (15e12 * 70e9 * 6)`。如果我们用 16M token 的 batch，把它分到 `16e6 / (2550 / 3) = 18,823` 颗芯片上（大约 2 个 8960 芯片的 pod），每颗芯片 `4.59e14` FLOPs，并以 50% 峰值利用率（MFU）运行，那么 **大约 17 天就能训练完**。很不错！但我们还能做得更好。

<p markdown=1 class="takeaway">**关于“临界 batch size”的提醒：**有点反直觉：当芯片数固定时，总 batch size 越小，我们越容易被通信卡住。数据并行与 FSDP 允许你扩到任意多芯片——前提是你也能持续增大 batch size！但实践中，batch 太大往往收益递减：梯度越来越“没噪声”，训练效果可能不再变好，甚至会不稳定。因此在“算力无限”的设定里，很多时候我们是从一个固定 batch size 出发（由 scaling laws 决定），给定很多芯片，然后再去找一种分片方式，让这么小的 batch 能在这么多芯片上跑得动。</p>

### 张量并行

**记号：** $$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$（这里用 $$Y$$ 是为了后面与 FSDP 组合）

在全分片数据并行里，我们搬的是权重；而另一条路是：把模型的前馈维度分片，把层内的激活在设备间搬来搬去——这就是 “1D 模型并行” 或 Megatron 分片<d-cite key="megatron"></d-cite>。它可以让我们在一个 pod 内用更小的有效 batch size 仍保持高效。下面图展示了把单个矩阵这样分片的例子：

{% include figure.liquid path="assets/img/model-parallelism.png" class="img-fluid" caption="<b>图：</b> 基础张量并行示意图。由于我们只在 Y 上分片激活（不同于 FSDP 在 X 上分片），因此激活在 X 上是复制的。用我们的语法就是：<b>A</b>[B, D<sub>Y</sub>] * <b>B</b>[D, F<sub>Y</sub>] -> <b>C</b>[B, F<sub>Y</sub>]。因为只在一个缩并维度上分片，通常需要在 matmul 前先 AllGather 激活 <b>A</b>。" %}

如图所示：**In\[B, D<sub>Y</sub>\] \*<sub>D</sub> W<sub>in</sub>\[D, F<sub>Y</sub>\] \*<sub>F</sub> W<sub>out</sub>\[F<sub>Y</sub>, D\] -> Out\[B, D<sub>Y</sub>\] 意味着我们必须在第一步 matmul 前 gather 激活。若激活比权重小，这会比 ZeRO 分片更便宜。**但这通常要叠加一定程度的 ZeRO 分片（让 gather 的量变小）才成立，这也是为什么实践中常把 ZeRO 与张量并行一起用。

{% details 这里给出张量并行的完整算法。 %}

<div markdown=1 class="algorithm">

**张量并行：**

**前向（Forward pass）：** 需要计算 Loss[B]

1.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(在关键路径上)*
2.  Tmp[B, F<sub>Y</sub>] = In[B, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(缩并维度不分片，无需通信)*
3.  Out[B, D] {U<sub>Y</sub>} = Tmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
4.  Out[B, D<sub>Y</sub>] = **ReduceScatter**(Out[B, D] {U<sub>Y</sub>}) *(在关键路径上)*
5.  Loss[B] = ...

**反向（Backward pass）：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D]、dW<sub>in</sub>[D, F<sub>Y</sub>]

1.  dOut[B, D<sub>Y</sub>] = ...
2.  dOut[B, D] = **AllGather**(dOut[B, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] = Tmp[B, F<sub>Y</sub>] \*<sub>B</sub> dOut[B, D]
4.  dTmp[B, F<sub>Y</sub>] = dOut[B, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(此处可丢弃 dOut[B, D])*
5.  In[B, D] = **AllGather**(In[B, D<sub>Y</sub>]) *(可与前向的 (1) 共享，从而跳过)*
6.  dW<sub>in</sub>[D, F<sub>Y</sub>] = dTmp[B, F<sub>Y</sub>] \*<sub>B</sub> In[B, D]
7.  dIn[B, D] {U<sub>Y</sub>} = dTmp[B, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(供前面层使用)*
8.  dIn[B, D<sub>Y</sub>] = **ReduceScatter**(dIn[B, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

{% enddetails %}

张量并行有个好处：它和我们简化 Transformer 的“两张矩阵”结构配合得很好。朴素做法可能是在两次 matmul 之后都做一次 AllReduce；但这里我们先做 **In[B, D<sub>Y</sub>] * W<sub>in</sub>[D, F<sub>Y</sub>] -> Tmp[B, F<sub>Y</sub>]**，再做 **Tmp[B, F<sub>Y</sub>] * W<sub>out</sub>[F<sub>Y</sub>, D] -> Out[B, D<sub>Y</sub>]**。于是我们只需在开头 AllGather **In**，结尾 ReduceScatter **Out**，而不是做 AllReduce。

**代价有多大？** 我们只建模前向（反向就是这里每步的转置）。在 1D 张量并行里：第一步前要 AllGather 激活，第二步后要 ReduceScatter 激活；数据类型是 bf16（2 字节）。我们来推导什么时候通信会成为瓶颈：

$$\begin{align}
T_\text{math} & = \frac{4 \cdot B \cdot D \cdot F}{Y \cdot C} \\
T_\text{comms} & =
\frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}\\
\textnormal{T} & \approx \max \left(\frac{4 \cdot B \cdot D \cdot F}{Y \cdot C}, \frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}\right)
\end{align}$$

要求计算时间大于通信时间，得到：

$$\begin{align}
\frac{4 \cdot B \cdot D \cdot F}{Y \cdot C} > \frac{2 \cdot 2 \cdot (B \cdot D)}{W_\text{ici}}
\end{align}$$

$$\begin{align}
\frac{F}{Y \cdot C} > \frac{1}{W_\text{ici}}
\end{align}$$

$$\begin{align}
F > Y \cdot \frac{C}{W_\text{ici}}
\end{align}$$

例如 TPU v5p 上，$C/W_{ici}=2550$（bf16），因此张量并行最多只能做到 $Y < F/2550$。如果用了多条 ICI 轴，$T_\text{comms}$ 会再除以 $M_Y$，于是变成 $Y < M_Y \cdot F/2550$。

<p markdown=1 class="takeaway">**要点：**当 $Y > M_Y \cdot F/2550$ 时，张量并行会变成通信受限。对多数模型这大概对应 8～16 路张量并行。</p>

**注意这个条件与计算精度无关**：例如 int8 在 TPU v5p 上 $$C_\text{int8}/W_{ici}$$ 会从 2550 变成 5100，但通信量也减半，两个 2 正好抵消。

**看几个例子：**

* 在 TPU v5p 上训练 LLaMA 3-70B：$$D=8192$$，$$F\approx 30{,}000$$，可以舒服地做 8 路张量并行，但 16 路会通信受限。8 路分片所需的 F 阈值约为 20k。
* Gemma 7B：$$F\approx 50k$$，通信受限发生在约 19 路张量并行；因此 16 路大概率仍能保持不错的效率。

### FSDP 与张量并行的组合

**记号：** $$\text{In}[B_X, D_Y] \cdot_D W_\text{in}[D_X, F_Y] \cdot_F W_\text{out}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y]$$

FSDP 与张量并行可以组合在一起，这是它们很棒的一点。把 **W<sub>in</sub>** 与 **W<sub>out</sub>** 在 X/Y 两个轴上都分片，既能省内存也能省计算。由于 batch 在 X 上分片，模型并行的 AllGather 激活量会变小；由于 F 在 Y 上分片，FSDP gather 权重的通信量也会变小。两者组合能把有效 batch size 再压低一截。

{% include figure.liquid path="assets/img/mixed-fsdp-model-parallelism.png" class="img-fluid" caption="<b>图：</b> FSDP + 张量并行的组合示意图：与前面几种不同的是，这里模型参数不再有重复拷贝。" %}

{% details 这里给出 FSDP + 张量并行的完整算法。虽然通信看起来很多，但因为激活做了 batch 分片、权重做了 tensor 分片，因此所有 AllGather/ReduceScatter 的对象都更小。 %}

<div markdown=1 class="algorithm">

**前向（Forward pass）：** 需要计算 Loss[B]

1.  In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
2.  W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可提前做)*
3.  Tmp[B<sub>X</sub>, F<sub>Y</sub>] = In[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>]
4.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可提前做)*
5.  Out[B<sub>X</sub>, D] {U<sub>Y</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D]
6.  Out[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(Out[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*
7.  Loss[B<sub>X</sub>] = ...

**反向（Backward pass）：** 需要计算 dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]、dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]

1.  dOut[B<sub>X</sub>, D<sub>Y</sub>] = ...
2.  dOut[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(dOut[B<sub>X</sub>, D<sub>Y</sub>]) *(在关键路径上)*
3.  dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>} = Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>B</sub> dOut[B<sub>X</sub>, D]
4.  dW<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>out</sub>[F<sub>Y</sub>, D] {U<sub>X</sub>})
5.  W<sub>out</sub>[F<sub>Y</sub>, D] = **AllGather**<sub>X</sub>(W<sub>out</sub>[F<sub>Y</sub>, D<sub>X</sub>]) *(可提前做)*
6.  dTmp[B<sub>X</sub>, F<sub>Y</sub>] = dOut[B<sub>X</sub>, D] \*<sub>D</sub> W<sub>out</sub>[F<sub>Y</sub>, D] *(此处可丢弃 dOut[B, D])*
7.  In[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(In[B<sub>X</sub>, D<sub>Y</sub>]) *(不在关键路径；也可与上一层的 (2) 共享)*
8.  dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>} = dTmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>B</sub> In[B<sub>X</sub>, D]
9.  dW<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>] = **ReduceScatter**<sub>X</sub>(dW<sub>in</sub>[D, F<sub>Y</sub>] {U<sub>X</sub>})
10. W<sub>in</sub>[D, F<sub>Y</sub>] = **AllGather**<sub>X</sub>(W<sub>in</sub>[D<sub>X</sub>, F<sub>Y</sub>]) *(可提前做)*
11. dIn[B<sub>X</sub>, D] {U<sub>Y</sub>} = dTmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W<sub>in</sub>[D, F<sub>Y</sub>] *(供前面层使用)*
12. dIn[B<sub>X</sub>, D<sub>Y</sub>] = **ReduceScatter**<sub>Y</sub>(dIn[B<sub>X</sub>, D] {U<sub>Y</sub>}) *(在关键路径上)*

</div>

{% enddetails %}

**FSDP 与 TP 怎么配？** 一个简单但非常关键的经验法则是：FSDP 主要在搬权重，张量并行主要在搬激活。这意味着当总 batch 变小（尤其是你做更多数据并行时），张量并行会更便宜，因为每个 shard 的激活更小：

* 张量并行需要 $$\mathbf{AllGather}_Y([B_X, D_Y])$$，当 $$X$$ 变大时它会变小。
* FSDP 需要 $$\mathbf{AllGather}_X([D_X, F_Y])$$，当 $$Y$$ 变大时它会变小。

因此把两者组合，我们还能把每副本的最小 batch size 再压低。我们用和上面同样的方法来算“最优的 FSDP 与 TP 配比”：

令 $$X$$ 为 FSDP 使用的芯片数，$$Y$$ 为张量并行使用的芯片数，总芯片数 $$N=XY$$。令 $$M_X$$ 与 $$M_Y$$ 分别为 FSDP 与 TP 各自跨的 mesh 轴数（两者之和大致为 3）。我们只建模前向（它的通信/FLOPs 比最高）。把上面算法里的通信项加起来：

$$T_\text{FSDP comms}(B, X, Y) = \frac{2\cdot 2\cdot D \cdot F}{Y \cdot W_\text{ici} \cdot M_X}$$

$$T_\text{TP comms}(B, X, Y) = \frac{2 \cdot 2 \cdot B \cdot D}{X \cdot W_\text{ici} \cdot M_Y}$$

对应的 FLOPs 时间为：

$$T_\text{math} = \frac{2\cdot 2 \cdot B \cdot D \cdot F}{N \cdot C}.$$

为了简化，我们做两个假设：第一，允许 $X$、$Y$ 取非整数值（只要正且满足 $XY=N$）；第二，假设 X 轴与 Y 轴上的通信可以完全相互重叠。第二个假设下，总通信时间为：

$$T_\text{comms} = \max\left(T_\text{FSDP comms}, T_\text{TP comms}\right)$$

在问“什么时候算力受限”之前，我们先找 $X$、$Y$ 的最优值，使通信最小。因为 FLOPs 与 $X$、$Y$ 无关，所以最优就是让 comms 最小。把 $T_\text{comms}$ 用 $X$ 与 $N$ 表示（$N$ 固定）：

$$T_\text{comms} (X) = \frac{4D}{W_\text{ici}} \max\left(\frac{F \cdot X}{N \cdot M_X}, \frac{B}{X \cdot M_Y}\right)$$

因为 $T_\text{FSDP comms}$ 随 $X$ 单调增，而 $T_\text{TP comms}$ 随 $X$ 单调减，最大值在两者相等处取到最小，因此：

$$\begin{align*}
\frac{FX_{opt}}{M_X} = \frac{BN}{X_{opt} M_Y} \rightarrow \\
X_{opt} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}
\end{align*}$$

这个公式非常有用：给定 $B$、$F$、$N$，它直接告诉你“最优的 FSDP 程度”。代入一组现实数字感受一下：$N=64$（4x4x4 芯片阵列）、$B=48{,}000$、$F=32768$，得到 $X\approx 13.9$。因此我们会选 $X=16$、$Y=4$，与最优值很接近。

<p markdown=1 class="takeaway">**要点：**训练时最优的 FSDP 程度通常为 $$X_{opt} = \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N}$$。</p>

回到我们对所有并行策略都在追问的问题：**什么时候会算力受限？** 由于可以重叠 FLOPs 与通信，算力受限要求：

$$\max\left(T_\text{FSDP comms}, T_\text{TP comms}\right) < T_\text{math}$$

令 $\alpha \equiv C/W_\text{ici}$（ICI 的算术强度），可化简为：

$$\max\left(\frac{F}{Y \cdot M_X}, \frac{B}{X \cdot M_Y}\right) < \frac{B \cdot F}{N \cdot \alpha}$$

由于我们选了 $X_{opt}$ 使左侧的 max 两项相等，我们可以代入 $X_{opt}$（并注意 $Y_{opt}=N/X_{opt}$）：

$$\frac{F}{N \cdot W_\text{ici} \cdot M_X} \sqrt{\frac{B}{F} \frac{M_X}{M_Y} N} < \frac{B \cdot F}{N \cdot C}$$

进一步化简得到：

$$ \sqrt{\frac{B\cdot F}{M_X \cdot M_Y \cdot N}} < \frac{B \cdot F}{N \cdot \alpha},$$

其中左边与通信时间成正比，右边与计算时间成正比。注意：计算时间随 batch 线性缩放，而通信时间随 batch 只按平方根缩放，因此二者之比也按平方根缩放：

$$ \frac{T_\text{math}}{T_\text{comms}} = \frac{\sqrt{BF}\sqrt{M_X M_Y}}{\alpha \sqrt{N}}. $$

要让比值 >1（算力受限），需要：

$$ \frac{B}{N} > \frac{\alpha^2}{M_X M_Y F}$$

代入 $F=32{,}768$、$\alpha=2550$、$M_XM_Y=2$（3D mesh 必然如此），得到大约 $B/N>99$。这相比纯数据并行/纯 FSDP（3D mesh 下 $B/N$ 需要 >850 才算力受限）大约赢了 8 倍。

<p markdown=1 class="takeaway">**要点：**把张量并行与 FSDP 结合，可以把所需的 $B/N$ 降到 $$2550^2 / 2F$$，也就是每芯片只要 ~100 的 batch 就可能保持算力受限；比只用 FSDP 小约 8 倍。</p>

下面我们画出在一组 4x4x4 芯片阵列上，最优混合 FSDP+TP 的 FLOPs/通信时间比，并与“只做 TP”与“只做 FSDP”对比。你会看到：batch 很大时纯 FSDP 最好；而当 batch/chip 介于 100～850 之间时，只有混合 FSDP+TP 才能保持算力受限。

{% include figure.liquid path="assets/img/mixed-fsdp-comms-2.png" class="img-fluid" caption="<b>图：</b> TPU v5p 4x4x4 slice、F=30k 时，最优混合 FSDP/TP 的 FLOPs/通信时间比。符合预期：纯 TP 的比值与 batch 无关；最优混合 FSDP+TP 随 $\sqrt{B}$ 变大；纯 FSDP 随 $B$ 变大。而在中间 batch 区间只有 FSDP+TP 的比值能超过 1。" %}

再看一个 TPU v5p 16x16x16 的例子：不同分片策略下，FLOPs 时间与通信时间随 batch 的变化如下：

{% include figure.liquid path="assets/img/math-comms-time.png" class="img-fluid" caption="<b>图：</b> 不同并行策略的通信耗时。黑色虚线是 matmul FLOPs 的耗时，因此任何曲线高于黑线的区域都是通信受限。可以看到所有策略在 batch size 低于 6e5 时都会通信受限，这与我们预期的 4096 * 2550^2 / (2 * 8192 * 4) = 4e5 大致一致。" %}

黑线是模型 FLOPs 的耗时；当它小于所有通信耗时时，必然通信受限。你会注意到黑线与绿线在约 `4e5` 相交，符合预测。

还有一个可交互动画（不同 batch size 下的总计算时间与通信时间）：

<div class="l-page">
  <iframe src="{{ 'assets/plotly/training-roofline.html' | relative_url }}" frameborder='0' scrolling='no' height="400px" width="100%"></iframe>
</div>

你会看到它与上面的分析基本一致（最小值大约在 FSDP=256、TP=16），可能会有些小偏差，因为各策略使用的轴数并非完全相同。

### 流水线并行

你可能已经发现：前面我们几乎没聊流水线并行。流水线是 GPU 并行里很重要的一条主线，但在 TPU 上相对没那么“必要”。简单说，流水线训练就是把模型层切到多个设备上，前向与反向时把激活在流水线 stage 之间传递。算法大概是：

1. 在 TPU 0 初始化数据，同时把权重沿 layer 维分片（例如结合 FSDP+TP 的流水线：$W_\text{in}[L_Z, D_X, F_Y]$）。
2. 在 TPU 0 跑第一层，把激活拷到 TPU 1；重复直到最后一台 TPU。
3. 计算 loss 以及其导数 $\partial L / \partial x_L$。
4. 从最后一个 stage 开始计算 $\partial L/\partial W_L$ 与 $\partial L/\partial x_{L-1}$，把 $\partial L/\partial x_{L-1}$ 传回上一个 stage，重复直到 TPU 0。

{% details 这里有一段（能跑的）Python 伪代码。 %}

这段伪代码可以在 Cloud TPU VM 上运行。它并不高效也不够真实，但能帮助你建立“数据如何在设备间流动”的直觉。

```python
batch_size = 32
d_model = 128
d_ff = 4 * d_model

num_layers = len(jax.devices())

key = jax.random.PRNGKey(0)

# Pretend each layer is just a single matmul.
x = jax.random.normal(key, (batch_size, d_model))
weights = jax.random.normal(key, (num_layers, d_model, d_model))

def layer_fn(x, weight):
  return x @ weight

# Assume we have num_layers == num_pipeline_stages
intermediates = [x]
for i in range(num_layers):
  x = layer_fn(x, weights[i])
  intermediates.append(x)

  if i != num_layers - 1:
    x = jax.device_put(x, jax.devices()[i+1])

def loss_fn(batch):
  return jnp.mean(batch ** 2)  # make up some fake loss function

loss, dx = jax.value_and_grad(loss_fn)(x)

for i in range(num_layers - 1, -1, -1):
  _, f_vjp = jax.vjp(layer_fn, intermediates[i], weights[i])
  dx, dw = f_vjp(dx)  # compute the jvp dx @ J(L)(x[i], W[i])
  weights[i] = weights[i] - 0.01 * dw  # update our weights

  if i != 0:
    dx = jax.device_put(dx, jax.devices()[i-1])
```

{% enddetails %}

**为什么这是个好主意？** 流水线有很多优点：stage 间通信很少，因此即使互联带宽不高也能训练很大模型。这在 GPU 上尤其有用，因为 GPU 不像 TPU 那样在 pod 内有密集的 ICI 互联。

**为什么它又很烦？** 你可能注意到上面伪代码里 TPU 0 经常是“闲着的”——它只在流水线的第一步与最后一步工作。这段空闲时间叫 pipeline bubble（流水线气泡），非常讨厌。常见缓解方式是 microbatching：把多个小 batch 连续送进流水线，让 TPU 0 在更大比例的 step time 里都有事做。

另一种思路是更精细地重叠三种 matmul：前向 $W_i @ x_i$，反向的 $dx$ matmul $W_i @ \partial L / \partial x_{i+1}$，以及 $dW$ matmul $\partial L / \partial x_{i+1} @ x_i$。因为三者都需要 FLOPs，如果调度得好，可以把 bubble 完全藏起来。DeepSeek v3 的论文<d-cite key="DeepSeek3"></d-cite>里给了他们 “bubble-free” 的流水线调度示意图：

{% include figure.liquid path="assets/img/deepseek-pipeline.png" class="img-fluid" caption="<b>图：</b> DeepSeek v3 的流水线调度（来自他们的<a href=\"https://arxiv.org/pdf/2412.19437\">论文</a>）。橙色是前向 matmul，绿色是 dL/dx matmul，蓝色是 dL/dW matmul。通过优先调度反向的 dL/dx 计算，可以避免 FLOPs 被“晾着”。" %}

由于对 TPU（pod 内互联更强、规模更大）来说流水线没那么关键，我们不展开讲太深。但理解流水线的关键瓶颈依然是个很好的练习。

### 跨 Pod 扩展

最大的 TPU slice 是 TPU v5p SuperPod：8960 芯片（2240 个 host）。要进一步扩展，就必须跨越数据中心网络（DCN）边界。每个 TPU host 上都有一个或多个 NIC（网卡），用以太网把 host 与其他 TPU v5p pod 相连。正如我们在[TPU 部分](../tpus)看到的：每个 host 大约有 200Gbps（25GB/s）的全双工 DCN 带宽，摊到每颗 TPU 约是 6.25GB/s 的全双工（egress）带宽。

通常跨 pod 扩展时，我们会在 ICI 域内做某种模型并行或 FSDP，然后在多个 pod 之间做纯数据并行。令 $N$ 为总 TPU 数，$M$ 为每个 ICI slice 的 TPU 数。要在 DCN 上做 AllReduce，可以在 pod 集合上做 ring-reduction。对反向来说：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{N \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{M \cdot W_\text{dcn}}$$

DCN 的总带宽会随 $M$ 增长（不像 ICI，单设备带宽是常数）：ICI 域越大，NIC 越多。化简可得 $T_\text{math} > T_\text{comms}$ 的条件：

$$\frac{B}{\text{slice}} > \frac{C}{W_\text{dcn}}$$

对 TPU v5p，$\frac{C}{W_\text{dcn}} \approx `4.46e14 / 6.25e9 = 71,360`。也就是说：想在 DCN 上高效扩展，需要每个 ICI 域（每个 pod）的 batch size 至少大到能“喂饱出网带宽”。

**这有多麻烦？** 举个具体例子：如果我们想在 TPU v5p 上训练 LLaMA-3 70B，batch size 取 2M token，且 $F\approx 30{,}000$。根据上文结论：

* 张量并行最多到 $Y = M_Y \cdot F/2550 \approx 11\cdot M_Y$。
* 只做 FSDP 时，只要 $B/N > 2550/M_X$ 就还算力受限。这意味着若 BS=2M，且用 3 条轴做数据并行，那么最多只能用大约 `~2400` 颗芯片（约一个 v5p pod 的四分之一）。
* 混合 FSDP+TP 的通信阈值是 $B/N < 2550^2/(2\cdot 30000)=108$，因此理论上可以扩到约 18k 芯片。但 v5p pod 最大只有 8k 芯片，所以再往上就必须用 DCN。

TL;DR：若 BS=1M，我们可以用一个很好的配方：大约 X（FSDP）=1024、Y（TP）=8；但 BS=2M 时需要跨 DCN。DCN 的算术强度是 `71,360`，因此只要保证每个 ICI 域的 batch size 大于它即可。这对我们并不难：例如 2 个 pod 时，每个 pod 的 BS 是 1M，每个 TPU 的 batch size 是 111，理论上很稳（可能略接近边界，但可接受）。

<p markdown=1 class="takeaway">**要点：**跨多个 TPU pod 扩展，用纯数据并行通常就够了——只要每个 pod 的 batch size 至少约 71k token。</p>

## 在 TPU 上训练 LLM 的要点

* 并行度越高、或 batch 越小，通常越容易通信受限：因为每芯片上的计算量变少了，遮不住通信。

* 在合理上下文长度（~32k）以内，我们可以把 Transformer 近似成一串 MLP block，并通过“每层两/三次主要 matmul 的分片方式”来定义不同并行策略。

* 训练时我们主要考虑 4 种并行策略：数据并行、FSDP、张量并行、以及 FSDP+张量并行混合；它们各自对应不同的带宽与算力约束。

| **策略**                                      | **描述**                                                                                                                                                                                  |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **数据并行**                                  | 激活按 batch 分片，其他都复制；反向对梯度做 all-reduce。                                                                                                                                   |
| **FSDP**                                      | 激活/权重/优化器都按 batch 分片；权重在用前 gather；梯度做 reduce-scatter。                                                                                                                |
| **张量并行（Megatron / 模型并行）**           | 激活沿 $$d_\text{model}$$ 分片，权重沿 $$d_{ff}$$ 分片；W<sub>in</sub> 前 gather 激活，W<sub>out</sub> 后 reduce-scatter 结果。                                                           |
| **混合 FSDP + 张量并行**                      | 结合上述两种：FSDP 负责 gather 模型分片后的权重；张量并行负责搬激活。                                                                                                                      |

并行策略的“公式”如下：

$$\small
\begin{array}{cc}
\text{Strategy} & \text{Formula}\\
\hline
\text{DP} & \text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D] \\
\text{FSDP} & \text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D] \\
\text{TP} & \text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y] \\
\text{TP + FSDP}  & \text{In}[B_X, D_Y] \cdot_D W_\text{in}[D_X, F_Y] \cdot_F W_\text{out}[F_Y, D_X] \rightarrow \text{Out}[B_X, D_Y] \\
\hline
\end{array}$$

* 每种策略都有一个“变成通信受限”的边界，取决于 per-device 的计算与通信。下面给出每层的计算与通信（假设 $$X$$ 对应 FSDP，$$Y$$ 对应张量并行）：

$$
\small
\begin{array}{ccc}
\text{Strategy} & \text{Compute per layer} & \text{Comms per layer} \\
& \text{(忽略 gating einsum)} & \text{(bytes，前向+反向)}\\
\hline
\text{DP} & 4BDF/X + 8BDF/X & 0 + 8DF \\
\text{FSDP} & 4BDF/X + 8BDF/X & 4DF + 8DF \\
\text{TP} & 4BDF/Y + 8BDF/Y & 4BD + 4BD \\
\text{FSDP + TP} & 4BDF/(XY) + 8BDF/(XY) & (4BD/X + 4DF/Y) + (8BD/X + 8DF/Y) \\
\hline
\end{array}$$

* 纯数据并行很少够用：模型+优化器状态常约为“参数量的 10 倍字节数”，因此很难在单卡塞下超过几十亿参数。
* 数据并行与 FSDP 会在 $$\text{每 shard 的 batch} < C/W$$ 时通信受限（网络的算术强度）。对 ICI 约为 2,550；对 DCN 约为 71,000。用更多并行轴可降低这一阈值。
* 张量并行会在 $$|Y| > F/2550$$ 时通信受限：对多数模型约为 8～16 路，且**与 batch size 无关**。
* 混合 FSDP+张量并行可以把 batch size 压到 $$2550^2/2F \approx 100$$，非常低。
* 跨 pod 的数据并行要求每个 pod 的 batch size 至少约 71,000，否则会被 DCN 卡住。
* 总体上：batch 很大或模型很小的时候，事情简单（DP 或 FSDP + 跨 pod DP 就行）。真正“有意思”的区间是中间：batch 不大不小，才需要精心设计分片。

## 练习题

我们用 LLaMA-2 13B 作为本节的例子。模型超参如下：

| hyperparam | value  |
| ---------- | ------ |
| L          | 40     |
| D          | 5,120  |
| F          | 13824  |
| N          | 40     |
| K          | 40     |
| H          | 128    |
| V          | 32,000 |

LLaMA-2 有独立的 embedding 与输出矩阵，并使用 gated MLP block。

**问题 1：** LLaMA-2 13B 有多少参数（我知道这题很傻，但请算一遍）？*注意：与[Transformer 数学](../transformers)一样，LLaMA-3 的 FFW 有 3 张大矩阵（两张 up-projection、一张 down-projection）。本节忽略了两张 gating einsum 矩阵，但它们在行为上与本节的 W<sub>in</sub> 相同。*

{% details 点此查看答案 %}

* FFW 参数：$$3LDF$$ = `8.5e9`
* Attention 参数：$$4DNHL$$ = `4.2e9`
* 词表参数：$$2VD$$ = `0.33e9`
* 总计：`8.5e9 + 4.2e9 + 0.33e9 = 13.0e9`，符合预期！

{% enddetails %}

**问题 2：** 假设我们用 BS=16M token 训练，并使用 Adam。暂时忽略并行：模型参数、优化器状态、激活总共要占多少内存？*假设参数用 bf16，优化器状态用 fp32，并且每层只 checkpoint 三次激活（在 3 个大 matmul 之后）。*

{% details 点此查看答案 %}

参数（bf16）+ 两份优化器状态（fp32，一阶与二阶动量）的总内存是 `(2 + 4 + 4) * 13e9 ~ 130GB`。按上面的 Transformer 图：前两次 matmul 后的激活形状是 $BF$，最后一次是 $BD$，因此 bf16 的 activation 总内存是 $2 \cdot L \cdot (BD + 2 * BF) = 2LB \cdot (D + 2F)$，代入得到 `2 * 40 * 16e6 * 5,120 * (1 + 2 * 2.7) ~ 4.2e13 = 42TB`（因为 `B=16e6`）。其他激活基本可忽略。

{% enddetails %}

**问题 3：** 假设我们在 TPU v5p 16x16x16 slice 上训练：序列长度 32k，总 batch size 3M token。权重用 bfloat16，优化器用 float32（同上）。

1. 能不能用纯数据并行？为什么？
2. 能不能用纯 FSDP？为什么？如果用纯 FSDP，每设备会占多少内存（假设只在 3 个大 FFW matmul 后做 checkpoint）？
3. 能不能用混合 FSDP+张量并行？为什么？如果能，$X$ 与 $Y$ 应该怎么选？每设备会占多少内存？只用屋顶线 FLOPs 估算并忽略 attention，在 40% MFU 下，每一步训练要多久？

{% details 点此查看答案 %}

先列几个数：序列长度 32k、总 batch 3M token，对应 sequence batch size 为 96。TPU v5p 的 16x16x16 slice 总 HBM 为 `393TB`。

1. 不能用纯数据并行：因为它会在每颗芯片上复制参数与优化器状态，而它们就已经约 130GB（见问题 2），超过单芯片 HBM（96GB）。

2. 先只看内存：把问题 2 里的 BS=16M 换成 3M，可得 checkpoint 激活总量约 `~7.86e12`，再加上 `1.3e11` 的优化器状态，总计接近 `8e12 = 8TB`。slice 总 HBM 是 `393TB`，因此内存上完全没问题。再看通信是否受限：4096 芯片、3 条轴并行时，最小可行 batch 大约是 `850 * 4096 = 3.48M` token，比我们的 3M 略大。因此这里会通信受限。结论是 **不能只用 FSDP**。

3. 现在主要问题是通信受限。混合 FSDP+张量并行要求每芯片 batch size 高于 $2550^2/2F$；这里该阈值是 235，因此理论上可行。用 $X_{opt}=\sqrt{(B/F)\cdot(M_X/M_Y)\cdot N}$：这里是 `sqrt(3e6 * 2 * 4096 / 13824) = 1333`，因此大致选 1024 路 DP、4 路 TP。每 TPU 内存与 (2) 相同；步时为 `6 * 3e6 * 13e9 / (4096 * 4.6e14 * 0.4) = 300ms`。

{% enddetails %}

<h3 markdown=1 class="next-section">第 5 部分就到这里！第 6 部分会把这些结论套到真实的 LLaMA 模型上，[点这里](../applied-training)！</h3>

## 附录

### 附录 A：推导反向传播的通信量

上面我们把一层的前向简化为：Out[B, D] = In[B, D] *<sub>D</sub> W<sub>in</sub>[D, F] *<sub>F</sub> W<sub>out</sub>[F, D]。那么反向需要哪些通信，该怎么推？

这可以从“单个 matmul **Y = X * A**”的导数关系直接得到：

$$\frac{dL}{dA} = \frac{dL}{dY}\frac{dY}{dA} = X^T \left(\frac{dL}{dY}\right)$$

$$\frac{dL}{dX} = \frac{dL}{dY}\frac{dY}{dX} = \left(\frac{dL}{dY}\right) A^T$$

据此我们得到（令 Tmp[B, F] 表示 In[B, D] * W<sub>in</sub>[D, F]）：

<div markdown=1 class="algorithm">

1. dW<sub>out</sub>[F, D] = Tmp[B, F] *<sub>B</sub> dOut[B, D]
2. dTmp[B, F] = dOut[B, D] *<sub>D</sub> W<sub>out</sub>[F, D]
3. dW<sub>in</sub>[D, F] = In[B, D] *<sub>B</sub> dTmp[B, F]
4. dIn[B, D] = dTmp[B, F] *<sub>F</sub> W<sub>in</sub>[D, F]

</div>

注意这些公式只是数学事实，没有提任何分片。反向传播要做的事，就是把这四个量算出来。因此要推导通信，我们只需要：拿到这四条式子里参与 matmul 的量（Tmp、dOut、W<sub>out</sub>、W<sub>in</sub>）在某个并行方案下的分片方式，然后用“分片矩阵乘法规则”去推导每一步需要哪些通信。注意 dOut 的分片方式与 Out 相同。
