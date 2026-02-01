---
layout: distill
title: "Transformer 数学：你需要知道的都在这"
# permalink: /main/
description: "这一节快速回顾 Transformer 架构，重点是怎么计算 FLOPs、字节数，以及其他常用的“算账指标”。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 4

previous_section_url: "../sharding"
previous_section_name: "第 3 部分：分片"

next_section_url: ../training
next_section_name: "第 5 部分：训练"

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

bibliography: main.bib

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: "点积计数"
  - subsections:
    - name: "前向与反向 FLOPs"
  - name: "Transformer 记账"
  - name: "全局 FLOPs 与参数量计算"
  - name: "其他零散数学"
  - subsections:
    - name: "稀疏与 Mixture-of-Experts"
    - name: "梯度检查点（checkpointing）"
    - name: "Key-Value（KV）缓存"
  - name: "这一节你该带走什么？"
  - name: "练习题"
  - name: "附录"
  - subsections:
    - name: "附录 A：Flash Attention 是怎么工作的？"
      id: appendix-a-how-does-flash-attention-work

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

## 点积计数

先从向量 $$x$$、$$y$$ 和矩阵 $$A$$、$$B$$ 开始，形状如下：

$$
\def \red#1{\textcolor{red}{#1}}
\def \green#1{\textcolor{green}{#1}}
\def \blue#1{\textcolor{blue}{#1}}
\def \purple#1{\textcolor{purple}{#1}}
\def \orange#1{\textcolor{orange}{#1}}
\def \gray#1{\textcolor{gray}{#1}}

\begin{array}{cc}
\textrm{数组}  & \textrm{形状} \\ \hline
x               & \textrm{[P]}   \\
y               & \textrm{[P]}   \\
A               & \textrm{[N P]} \\
B               & \textrm{[P M]} \\
\hline
\end{array}
$$

- 向量点积 $$x \cdot y$$ 需要 $$P$$ 次加法与 $$P$$ 次乘法，总计 $$2P$$ 次浮点运算（FLOPs）。
- 矩阵-向量乘 $$Ax$$ 相当于对 $$A$$ 的每一行做一次点积，共 $$N$$ 次点积，因此是 $$2NP$$ FLOPs。
- 矩阵-矩阵乘 $$AB$$ 可以看成对 $$B$$ 的每一列做一次矩阵-向量乘；共有 $$M$$ 列，因此总计 $$2NPM$$ FLOPs。
- 更一般地，如果有更高维数组 $$C$$ 与 $$D$$，其中一些维度是 <span style="color:red">缩并维度（CONTRACTING）</span>，一些维度是 <span style="color:blue">批维度（BATCHING）</span>（例如 $$C[\blue{GH}IJ\red{KL}], D[\blue{GH}MN\red{KL}]$$），那么这次 contraction 的 FLOPs 开销等于：把所有维度相乘（批维度与缩并维度只算一次），再乘以 2（例如 $$2\blue{GH}IJMN\red{KL}$$）。注意：一个维度只有同时出现在两个乘数里才算 batching。（如果完全没有缩并维度，只是逐元素乘，那么就不需要那个系数 2。）

$$
\begin{array}{ccc}
\textrm{操作} & \textrm{FLOPs} & \textrm{数据量} \\
\hline
x \cdot y  & 2P   & 2P      \\
A x        & 2NP  & NP + P  \\
AB         & 2NPM & NP + PM \\
[c_0,...,c_N] \cdot [d_0,...,d_N] &
2 \prod c_i \times \prod_{\substack{d_j \notin \blue{BATCH} \\ d_j \notin \red{CONTRACT}}} d_j
&
  \prod c_i + \prod d_j \\
\hline
\end{array}
$$

你可以特别记住：矩阵-矩阵乘法的*计算量*是三次增长 $$O(N^3)$$，而数据搬运只需要二次增长 $$O(N^2)$$。也就是说矩阵越大，反而越容易把算力“喂满”（更容易变成算力受限）。这在算法里非常少见，也解释了为什么我们喜欢用以矩阵乘法为主的架构——它天生适合规模化！

{% include figure.liquid path="assets/img/matmul-flops.gif" class="img-fluid" %}

### 前向与反向 FLOPs

训练时，我们并不真正关心某次矩阵乘法的输出本身，而更关心它对参数的导数。因此反向传播会做更多 FLOPs。

假设 **B** 是网络里的一张权重矩阵，**A** 是输入激活，且 **C = A B**。由链式法则，损失 **L** 对 **B** 的导数是：

$$\frac{\partial L}{\partial B} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial B} = A^T \left(\frac{\partial L}{\partial C}\right)$$

这需要 $2NPM$ FLOPs（因为沿 $N$ 维缩并）。同理，损失对 **A** 的导数是：

$$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial A} = \left(\frac{\partial L}{\partial C}\right) B^T$$

同样是 $2NPM$ FLOPs，因为 **dL/dC** 的形状是 $$[N, M]$$。虽然这不是“对参数的导数”，但它会被用于更前一层的参数梯度计算（正如 dL/dC 被用于上面 dL/dB 的计算）。

把前向与反向加起来：**训练时总 FLOPs 是 6NPM**，而推理时只是 2NPM（前向）。也就是说：前向 2NPM，反向 4NPM。由于 $$PM$$ 正好是这张矩阵的参数量，这也就是著名的近似：训练时 Transformer 的 FLOPs 约为 $$6 \cdot \text{参数量} \cdot \text{token 数}$$——每个 token 需要 $$6 \cdot \text{参数量}$$ FLOPs。后面我们会给出更严谨一点的推导。

## Transformer 记账

Transformer 是未来——至少现在就是。几年前它还只是诸多架构之一；但今天你基本躲不开它，所以熟悉它的各种细节很值得。这里不再重讲架构本身，[这篇博客](https://jalammar.github.io/illustrated-transformer/) 和[原始 Transformer 论文](https://arxiv.org/abs/1706.03762)可以作为参考。

下面是 Transformer decoder 的一层示意图：

{% include figure.liquid path="assets/img/transformer-diagram.png" class="img-fluid" caption="<b>图：</b> 标准 Transformer 的单层结构（从上到下）。我们用“单字母”约定来表示数组的形状与布局：缩并维度用红色标出，batch 维度用蓝色标出。在一个算子里，左上角是输入形状，右上角是参数形状，下面是输出形状。例如，BTD 是 gating einsum 的输入形状，DF 是权重形状。" %}

**注（gating einsum）：** 上图使用了 “[gating einsum](https://arxiv.org/abs/2002.05202)”<d-cite key="glu"></d-cite>：把上投影矩阵拆成两张矩阵（图里的 $W_\text{In1}$ 与 $W_\text{In2}$），两路输出做逐元素乘法，形成一种“门控”。不是所有 LLM 都用它，因此你有时会看到只用一张 $W_\text{In}$，那么 MLP 的参数量就是 2DF 而不是 3DF。通常为了保持参数量一致，会把 D 与 F 做相应调大。不过，LLaMA、DeepSeek 等许多模型都用了某种形式的 gating einsum。

**注 2（MHA 注意力）：** 自注意力里 T 和 S 相同；交叉注意力里它们可以不同。普通 Multi-Head Attention（MHA）里，N（Q heads）与 K（KV heads）相同；而 [Multi-Query Attention](https://arxiv.org/abs/1911.02150)（MQA）<d-cite key="mqa"></d-cite> 里 K=1；[Grouped MQA](https://arxiv.org/abs/2305.13245)（GMQA）<d-cite key="gmqa"></d-cite> 里只要求 K 能整除 N。

## 全局 FLOPs 与参数量计算

下面我们按“每层”来算 FLOPs，这样就不用到处写 **L** 的系数；最后再乘回层数即可。

### MLP

Transformer 的 MLP 通常包含两次输入 matmul（之后逐元素组合）和一次输出 matmul：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{in1}[\red{D}, F] & 6BTDF & DF \\[10pt]
A[B,T,\red{D}] \cdot W_{in2}[\red{D}, F] & 6BTDF & DF \\[10pt]
\sigma\left(A_{in1}\right)[B,T, F] * A_{in2}[B,T, F] & \gray{O(BTF)} \\[10pt]
A[B,T,\red{F}] \cdot W_{out}[\red{F}, D] & 6BTDF & DF \\[10pt]
\hline \\
& \approx 18BTDF & 3DF
\end{array}
$$

### Attention（注意力）

考虑通用的 grouped-query attention：Q 与 KV 的 head 数不同。假设 Q/K/V 投影的 head 维度都是 H，那么 **QKVO** 四次 matmul 的成本大致是：

$$
\begin{array}{ccc}
\textrm{operation} & \textrm{train FLOPs} & \textrm{params} \\
\hline \\
A[B,T,\red{D}] \cdot W_{Q}[\red{D}, N, H] & 6BTDNH & DNH \\[10pt]
A[B,T,\red{D}] \cdot W_{K}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{D}] \cdot W_{V}[\red{D}, K, H] & 6BTDKH & DKH \\[10pt]
A[B,T,\red{N}, \red{H}] \cdot W_{O}[\red{N}, \red{H}, D] & 6BTDNH & DNH \\[10pt]
\hline \\ & 12BTD(N+K)H & 2D(N+K)H
\end{array}
$$

而点积注意力（dot-product attention）会更“绕”一点：它基本等价于一个 $$TH \cdot HS$$ 的 matmul（在 $$B$$ 与 $$K$$ 维上做 batch），加一个 softmax，再做一个 $$TS \cdot SH$$ 的 matmul（同样在 $$B$$ 与 $$K$$ 上 batch）。我们用蓝色标出 batch 维：

$$
\begin{array}{cc}
\textrm{operation} & \textrm{train FLOPs} \\
\hline \\[3pt]
Q[\blue{B}, T, \blue{K}, G, \red{H}] \cdot K[\blue{B}, S, \blue{K}, \red{H}]
& 6BTSKGH = 6BTSNH  \\[3pt]
\textrm{softmax}_S \;\; L[B, T, S, K, G] & \gray{O(BTSKG) = O(BTSN)} \\[3pt]
S[\blue{B}, T, \red{S}, \blue{K}, G] \cdot V[\blue{B}, \red{S}, \blue{K}, H]
& 6BTSKGH = 6BTSNH \\[3pt]
\hline \\
& \approx 12BTSNH = 12BT^2NH \\
\end{array}
$$

**注（causal mask）：** 绝大多数现代 Transformer 用的是 causal mask（而不是双向注意力）。此时点积相关的“有效 FLOPs”大约会减少一半。想在实现里真正得到这 1/2 的收益，需要用专门的 attention kernel，而不是朴素的 einsum。

### 其他算子

Transformer 里还有一些别的算子。LayerNorm 相对便宜，一阶估算时可以忽略。还有最后那张很大的（但不是 per-layer 的）unembedding 矩阵乘法。

$$
\begin{array}{ccc}
\textsf{operation} & \textsf{train FLOPs} & \textsf{params} \\
\hline \\
\textrm{layernorm}_D \;\; A[B,T,\red{D}] & \gray{O\left(BTD\right)} & \gray{D} \\[10pt]
A[B,T,\red{D}] \cdot W_{unembed}[\red{D}, V] & 6BTDV & DV \\
\end{array}
$$

### Transformer FLOPs 的经验法则

如果我们在短上下文训练里忽略点积注意力本身的成本，那么所有层的总 FLOPs 是：

$$
\begin{align*}
(18BTDF + 12BTD(N+K)H)L = 6 *BT * (3DF + 2D(N+K)H)L \\ = 6 * \textrm{num tokens} * \textrm{parameter count}
\end{align*}
$$

这就得到一个著名的经验法则：在忽略注意力 FLOPs 的情况下，dense Transformer 的训练 FLOPs 约为 $$6 \cdot \text{token 数} \cdot \text{参数量}$$。（unembedding 也是类似的 matmul：$6BTDV$ FLOPs、$DV$ 参数量，因此也符合这条法则。）

### 注意力成本随上下文长度的占比

如果把点积注意力的成本也算进去，并假设 $$F=4D$$、$$D=NH$$（常见设置）、以及 $$N=K$$：

$$\small{\frac{\textrm{attention FLOPs}}{\textrm{matmul FLOPs}} = \frac{12BT^2NH}{18BTDF + 24BTDNH} = \frac{12BT^2D}{4*18 BTD^2 + 24 BTD^2} = \frac{12BT^2D}{96 BTD^2} = \frac{T}{8D}}$$

因此一个关键结论是：**训练时，点积注意力的 FLOPs 要到 T>8D 才会变成主导。** 如果 D≈8k，那就要到 ~64k token。直觉上也合理：MLP 越大，注意力 FLOPs 的相对重要性越低。对大模型来说，“注意力二次方成本”并没有想象中那么妨碍长上下文训练。当然，对小模型（例如 Gemma-27B）情况会更早出现：D=4608，则注意力在 32k 左右就会开始主导。Flash Attention 也能进一步缓解长上下文的成本，我们会在[附录 A](#appendix-a-how-does-flash-attention-work)里简要解释。

## 其他零散数学

### 稀疏与 Mixture-of-Experts

简单聊一下 Mixture of Experts（MoE）模型<d-cite key="moe"></d-cite>：它把标准 Transformer 里那块“稠密 MLP”替换为一组独立 MLP（专家），并通过路由动态选择使用哪些专家。粗略来说：**MoE 就像“每层有 E 份 MLP 的稠密模型”**，只不过每个 token 只激活其中 $k$ 个专家（通常 $k \ll E$）。比值 $E/k$ 称为稀疏度，常见在 8–64 之间（例如 [DeepSeek v3](https://arxiv.org/pdf/2412.19437) 基本是 $k=8$、$E=256$）。这会把总参数量按 $O(E)$ 增大，但每个 token 实际使用的激活参数量只按 $k$ 增加（相对稠密模型）。

{% include figure.liquid path="assets/img/moe.png" class="img-fluid img-small" caption="<b>图：</b> 一个包含 $n$ 个专家的 MoE 层：gate 把每个 token 路由到其中 $k$ 个专家上，这 $k$ 个 MLP 的输出再相加。参数量是 $n$ 倍，但每个 token 只用到 $k$ 份。<a href=\"https://deepgram.com/learn/mixture-of-experts-ml-model-guide\">来源</a>。" %}

与稠密模型相比，MoE 会引入新的通信：主要是两个 AllToAll（MoE block 之前与之后各一次），把 token 分发到对应专家上，再把结果带回“归属设备”。<d-footnote>严格说，只有当 data 或 sequence 的分片轴与 experts 的分片轴相同，这一步才会发生。</d-footnote>但正如上一节所见：在双向 ring 下，AllToAll 的成本大约只是同等 AllGather 的 1/4。

### 梯度检查点（checkpointing）

从算法角度看，反向传播是在用计算换内存：如果想避免反向计算变成 $$O(n_\text{layers}^2)$$ 的 FLOPs，你通常需要 **$$O(n_\text{layers})$$ 的内存**来保存前向过程中产生的中间激活。虽然这比“二次计算”更好，但内存代价非常夸张：假设一个模型的 $$B \cdot T = 4M$$（每个 batch 总 token 数 4M）、L=64、D=8192，并且我们尽量避免任何不必要的反向重算，那么大约需要保存 $$2 * 20$$ 个中间激活节点，bfloat16 下总量约为 $$2 * 20 * B * T * D * L = 84TB$$。其中 20 大致来自于上面那张 Transformer 图里“需要保留的中间节点数”，例如：

$$f(x) = \exp(g(x))$$

$$\frac{df}{dx} = \exp(g(x)) \cdot \frac{dg}{dx}$$

为了避免重算，我们需要保存 $$g(x)$$ 以及 $$\exp(g(x))$$。为了不把内存吃爆，我们可以选择只保存一部分中间激活。常见策略有：

* **Block remat：** 只保存每一层的输入。这是最激进的一种：每层只存 1 个 checkpoint，上面例子里只需要保存 4.2TB。但代价是反向里几乎要重做全部前向 FLOPs，等价于把 FLOPs 从 $$6ND$$ 提升到接近 $$8ND$$。
* **只存大 matmul：** 另一个简单策略是只保存大矩阵乘法的输出。这能避免在反向里重算大 matmul，但仍会重算一些激活函数与注意力里的部分操作。这样每层要保存的“节点数”可以从 20 降到接近 7。

这当然不是完整列表。在 JAX 里，通常用 `jax.remat` / `jax.checkpoint` 来控制（更多见[这里](https://jax.readthedocs.io/en/latest/_autosummary/jax.checkpoint.html)）。

### Key-Value（KV）缓存

在[第 7 部分](../inference)我们会看到：LLM 推理有两块关键流程：prefill 与 generation。

* **Prefill**：处理长 prompt，并把注意力相关的激活保存到 Key-Value Cache（KV Cache）里，供 generation 使用；具体来说就是注意力块里的 key/value 投影。
* **Generation**：把多个 KV cache batch 在一起，对每个请求采样新 token。

因此每个 KV cache 可以看成一个大小为 $[2, S, L, K, H]$ 的数组（2 表示 key 与 value）。这其实非常大！如果用 int8，KV cache 总大小是 $2SLKH$。对一个中等规模模型：上下文 8k、64 层，并且 $KH = NH = D = 8192$，则大小为 $2 \cdot 8192 \cdot 64 \cdot 8192 = 8\text{GiB}$。你就能理解为什么我们想要 GMQA（让 $K \ll N$）了。

## 这一节你该带走什么？

* Transformer 的参数量与 FLOPs 并不难算。下面给出一个常用汇总，假设 MHA（batch size 为 B、词表大小为 V、序列长度为 T、D=d<sub>model</sub>、F=d<sub>ff</sub>）：

| Component     | Params per layer          | Training FLOPs per layer      |
| :------------ | :------------------------ | :---------------------------- |
| **MLP**       | 3DF                       | 18BTDF                        |
| **Attention** | 4DNH                      | 24BTDNH \+ 12BT<sup>2</sup>NH |
| **Other**     | D                         | BTD                           |
| **Vocab**     | DV (total, not per-layer) | 12BTDV                        |

* MLP 的参数量通常主导总参数量；并且只要序列长度 $T < 8D$，MLP 也会主导 FLOPs 预算。
* 在合理上下文长度下，训练总 FLOPs 可以用 $$6 \cdot \text{num_params} \cdot \text{num_tokens}$$ 很好地近似。
* 推理时，每条请求的 KV cache 大约是 $$2 \cdot S \cdot L \cdot K \cdot H$$（K 为 KV heads 数）；一些结构改动可以把它降下来。

## 练习题

**问题 1：** 一个模型取 $D=4096$、$F=4\cdot D$、$V=32{,}000$、$L=64$，它总共有多少参数？其中注意力参数占多少比例？KV cache 每个 token 多大？*可假设 $N\cdot H=D$，并使用 multi-head attention 且 KV 用 int8。*

{% details 点此查看答案 %}

1. 总参数量近似为 $$L \cdot (3DF + 4DNH + D) + 2DV$$。代入数值：$$64 \cdot (3 \cdot 4e3 \cdot 16e3 + 4 \cdot 4e3 \cdot 4e3 + 4e3) + 2 \cdot 4e3 \cdot 32e3 = 16e9$$，约 16B 参数。
2. 注意力参数占比一般为 $$4DNH / (4DNH + 3DF) = 4D^2 / (4D^2 + 12D^2) = 1/4$$，也就是约 1/4 的参数在注意力里。
3. 每个 token 的 KV cache（int8）大小是 $$2 \cdot L \cdot N \cdot H = 2 \cdot 64 \cdot 4096$$，约 `512kB / token`。

{% enddetails %}

**问题 2：** 在网格 `{‘X': 4, ‘Y': 8, ‘Z': 4}` 上执行 A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F] 需要多少总 FLOPs？每个 TPU 实际做多少 FLOPs？

{% details 点此查看答案 %}

这次操作的“理论 FLOPs”是 $$2 \cdot B \cdot D \cdot F$$。但由于计算没有沿 Z 维分片，我们实际上多做了 Z 份 FLOPs，因此总 FLOPs 是 $$2 \cdot B \cdot D \cdot F \cdot Z$$。而计算沿其他维分片，因此每设备的 FLOPs 大致为 $$2 \cdot B \cdot D \cdot F / (X \cdot Y)$$。

{% enddetails %}

**问题 3：** 计算 $A[I,J,K,L] * B[I,J,M,N,O] \rightarrow C[K,L,M,N,O]$ 需要多少 FLOPs？

{% details 点此查看答案 %}

按上面的规则：I 与 J 是缩并维度，K/L/M/N/O 是非缩并维度；没有 batching 维，因此 FLOPs 是 $$2 \cdot I \cdot J \cdot K \cdot L \cdot M \cdot N \cdot O$$（所有维度乘起来再乘 2）。如果有共享轴（batching），它只会被算一次。

{% enddetails %}

**问题 4：** 自注意力（忽略 Q/K/V/O 投影）的算术强度是多少？*把答案写成 Q 与 KV 长度 T、S 的函数。* 在什么上下文长度下注意力会 FLOPs 受限？给定 TPU 的 HBM 带宽，画出上下文变长时“注意力相对 FFW block 的有效成本”如何变化。

{% details 点此查看答案 %}

自注意力需要加载 $$Q$$、$$K$$、$$V$$，计算 $$\text{softmax}(Q \cdot K) \cdot V$$，再把结果写回 HBM。实际会用 Flash Attention，因此这里的估算有一些 caveat；但粗略来说，bf16 的自注意力做的是：

$$\text{Q[B,T,N,H]} \rightarrow_\text{reshape} \text{Q[B, T, K, G, H]} \cdot \text{K[B, S, K, H]} \rightarrow \text{O[B, T, S, K, G]}$$

$$U=\text{softmax}_S(\text{O[B, T, S, K, G]})$$

$$\text{U[B, T, S, K, G]} \cdot \text{V[B, S, K, H]} \rightarrow \text{X[B, T, K, G, H]}$$

总字节数是 $$2 * \text{sizeof}(Q) + 2 * \text{sizeof(K or V)} = 4BTNH + 4BSKH = 4BHK * (TG + S)$$，总 FLOPs 是 $$4BTSNH + O(BTSN)$$，因此算术强度是 $$4BTSKGH / (4BHK * (TG + S))$$。

prefill 时 $$S=T$$，算术强度是 $$4BT^2KGH / 4BHKT \cdot (G+1) = TG/(G + 1) = O(T)$$。generation 时 $$T=1$$，得到 $$4BSKGH / (4BHK \cdot (G + S)) = SG / (G + S) \rightarrow G$$（假设 $$S$$ 很大）。从某种解读下，在不做 sequence 分片时，prefill/训练阶段自注意力在 S=240 左右就会算力受限；generation 阶段由于 $$G$$ 很小，基本不可能算力受限。不过你也能看到：增大 $$G$$ 会让它更接近算力受限。

{% enddetails %}

**问题 5：** 在什么序列长度下，自注意力 FLOPs 与 QKVO 投影 FLOPs 相等？

{% details 点此查看答案 %}

这等价于解 $$24BTDNH = 12BT^2NH$$。化简得到 $$2D=T$$。例如 $$D=4096$$ 时，$T=8192$。这说明：对大多数常见上下文长度，matmul FLOPs 通常更大。

{% enddetails %}

**问题 6：** 假设前向时我们只保存 Transformer 一层里 7 次主要 matmul 的输出（Q/K/V/O + 三张 FFW 矩阵）。那么反向传播为了“重物化（rematerialize）”需要额外重算多少 FLOPs？

{% details 点此查看答案 %}

只保存 7 个 matmul 输出（Q、K、V、O、W₁、W₂、W₃）意味着反向里必须重算两次注意力 matmul：

$$QK^{\top} \quad\text{and}\quad \operatorname{softmax}(QK^{\top})V.$$

以便得到 $\frac{\partial L}{\partial W_\text{O}}$。

每个都是一个 $T\times T$ 的 matmul，并在 $B$ 个序列与 $N$ 个 heads 上做 batch，因此额外 FLOPs 为：

$$4 \; B \, T^{2} \, N \, H.$$

此外还会重算：
1. $O(BTD)$（用于 $\frac{\partial L}{\partial W_\text{In1}}$ 与 $\frac{\partial L}{\partial W_\text{In2}}$）。
2. $O(BTF)$（用于 $\frac{\partial L}{\partial W_\text{Out}}$）。

{% enddetails %}

**问题 7：** DeepSeek v3 说它用 2.79M H800 小时训练了 14.8T tokens（[来源](https://arxiv.org/pdf/2412.19437v1)）。已知它有 37B “激活参数”（activated parameters），他们大致达到了多少硬件利用率？*提示：它们用了不带结构化稀疏的 FP8 FLOPs。*

{% details 点此查看答案 %}

查 [规格表](https://lenovopress.lenovo.com/lp1814.pdf)：FP8（带稀疏）峰值是 3,026 TFLOPs/s；不带稀疏通常按一半算，即 `1.513e15` FLOPs/s。2.79M H800 小时对应总 FLOPs：

`2.79e6 * 1.513e15 * 60 * 60 = 1.52e25`。

以激活参数 37B 估算，本次训练大约需要：

`6 * 37e9 * 14.8e12 = 3.3e24` FLOPs。

因此 FLOPs 利用率大约是 `3.3e24 / 1.52e25 = 21.7%`。

{% enddetails %}

**问题 8：** MoE 模型每层有 $E$ 份稠密 MLP，每个 token 激活其中 $k$ 个专家。若在 TPU v5e 上权重用 int8，想让 MoE 处于算力受限（compute-bound），token batch size 至少要多大？对 DeepSeek（256 个 routed expert、$k=8$）来说，这个数字是多少？

{% details 点此查看答案 %}

因为有 $E$ 份专家（int8），对每张权重矩阵，需要加载 $E\cdot D\cdot F$ 字节。每个 token 激活 $k$ 个专家，因此对每张权重矩阵有 $2\cdot k\cdot B\cdot D\cdot F$ FLOPs。要在 bfloat16 FLOPs 下算力受限，需要算术强度超过 240；当 $(2\cdot k\cdot BDF)/EDF > 240$，也就是 $k\cdot B/E > 120$ 时成立。

因此需要 $B > 120 \cdot E/k$ 才能算力受限。对 DeepSeek：$B > 120 \cdot 256 / 8 = 3840$。在 generation 场景里，这是个非常大的 batch size。

{% enddetails %}

<h3 markdown=1 class="next-section">第 4 部分就到这里！第 5 部分会讲如何扩展 Transformer 训练，[点这里](../training)！</h3>

## 附录

### 附录 A：Flash Attention 是怎么工作的？ {#appendix-a-how-does-flash-attention-work}

对于“把 Transformer 扩展到超长上下文”，传统的反对意见是：注意力的 FLOPs 与内存占用会随上下文长度二次增长。确实，注意力里的 QK 乘法的形状是 $[B, T, S, N]$：B 是 batch size，S/T 是 Q 与 K 的序列维度，N 是 head 数。但这句话有几个很关键的 caveat：

1. 如前所述，尽管是二次增长，但注意力 FLOPs 只有在 $$S > 8\cdot D$$ 时才会主导；而且训练时，一张注意力矩阵的内存相比于内存里那堆权重与 activation checkpoints（尤其是被分片后）其实并不算大。
2. 我们不需要把整张注意力矩阵物化出来才能算注意力！我们可以按块计算局部的和与最大值，从头到尾都只物化一小块。总 FLOPs 仍是二次的，但内存压力会大幅降低。

第二点最早由 [Rabe 等人（2021）](https://arxiv.org/abs/2112.05682) 提出，后来在 [Flash Attention 论文](https://arxiv.org/abs/2205.14135)（Dao 等人，2022）里系统化。核心思路是：把 K/V 按块切开；对每块计算局部 softmax 与一些辅助统计量，再把统计量传给下一块，让下一块把自己这块的信息融合进去。具体而言，我们维护：

1. **M：** 沿序列维度 $$q\cdot k$$ 的 running max
2. **O：** running 的完整注意力输出（softmax 后乘 V 的累计结果）
3. **L：** running 的分母 $$\sum_i \exp(q \cdot k_i - \text{running max})$$

借助这些量，我们就能用常数级内存更新新的 max、running sum 与 running output。用“很粗略”的方式写，注意力大概是：

$$\text{Attn}(Q, K, V) = \sum_i \frac{\exp(Q \cdot K_i - \max_j Q \cdot K_j) V_i}{\sum_l \exp(Q \cdot K_l - \max_j Q \cdot K_j)}$$

其中减去 max 是为了数值稳定；由于 $$\sum_i \exp(a_i + b)=\exp(b)\sum \exp(a)$$，这个变换不会改变结果。只看上面分母：假设 key 向量被切成两个相邻块 $$K^1$$ 与 $$K^2$$，分别计算局部 softmax 的和 $$L^1$$ 与 $$L^2$$：

$$L^1 = \sum_i \exp(Q \cdot K_i^1 - \max_j Q \cdot K_j^1)$$

$$L^2 = \sum_i \exp(Q \cdot K_i^2 - \max_j Q \cdot K_j^2)$$

那么我们可以用

$$L^\text{combined} = \exp(M^1 - \max(M^1, M^2)) \cdot L^1 + \exp(M^2 - \max(M^1, M^2)) \cdot L^2$$

把它们合并成“两个块一起”的完整分母，其中

$$M^1 = \max_j Q \cdot K_j^1 \text{ and } M^2 = \max_j Q \cdot K_j^2$$

完整 softmax 也能用同样方式合并，从而支持对任意长序列做累积。下面是 Flash Attention 论文里的完整算法：

{% include figure.liquid path="assets/img/flash-algo.png" class="img-fluid" %}

从硬件角度看，这让我们可以把一块 Q 放进 VMEM（算法图里称为 on-chip SRAM），这样每次迭代只需要加载 KV 的一个 chunk，从而提高算术强度；同时 running statistics 也能放在 VMEM 里。

最后强调一个对训练很关键、也有点微妙的点：Flash Attention 的 VJP（反向模式导数）之所以可行，利用了 softmax 的一个性质。定义中间 softmax 数组：

$$S_{ij} = \frac{e^{\tau q_i \cdot k_j}}{\sum_l e^{\tau q_i \cdot k_l}}$$

在注意力里，我们能从反向的 *dO* 与 *V* 得到 *dS*：

$$dS_{ij} = dO_{id} \cdot_d V_{jd} = \sum_d dO_{id} V_{jd}$$

把这个梯度反传到 Q 与 K 时，会有：

$$d(q_i \cdot k_j) = (dS_{ij} - S_{ij} \cdot_j dS_{ij}) S_{ij}$$

关键在于：我们可以把一个沿 key 的大维度（length）上的 contraction，替换为一个沿 feature 深度（depth）的小维度上的本地 contraction：

$$\begin{align*}
S_{ij} \cdot_j dS_{ij} &= \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} \sum_d dO_{id} V_{jd} \\
&= \sum_d dO_{id} \sum_j \frac{e^{\tau q_i \cdot k_j}}{\sum_k e^{\tau q_i \cdot k_k}} V_{jd} \\
&= \sum_d dO_{id} O_{id} \\
&= dO_{id} \cdot_d O_{id}
\end{align*}$$

这个替换对实现“按序列分块的本地 VJP 计算”至关重要，也让 ring attention 等更聪明的分片方案成为可能。
