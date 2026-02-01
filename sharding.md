---
layout: distill
title: "分片矩阵：如何相乘"
# permalink: /main/
description: "训练大模型时，我们必须把参数或输入拆到许多加速器上（分片，shard）。而 LLM 的主要计算几乎都是矩阵乘法，所以理解分片训练，本质就是理解“矩阵被拆开后怎么做乘法”。本节基于 TPU 通信原语的开销，建立一套简单的分片矩阵乘法分析方法。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 3

previous_section_url: "../tpus"
previous_section_name: "第 2 部分：TPU"

next_section_url: ../transformers
next_section_name: "第 4 部分：Transformer 数学"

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
  - name: "分片记号与集合通信"
  - subsections:
    - name: "统一的分片记法"
    - name: "代码里怎么写？"
  - name: "分片数组上的计算"
  - subsections:
    - name: "案例 1：两个乘数矩阵的缩并维度都没分片"
      id: case-1-neither-multiplicand-has-a-sharded-contracting-dimension
    - name: "案例 2：只有一个乘数矩阵的缩并维度被分片"
      id: case-2-one-multiplicand-has-a-sharded-contracting-dimension
    - name: "案例 3：两个乘数矩阵的缩并维度都被分片"
      id: case-3-both-multiplicands-have-sharded-contracting-dimensions
    - name: "案例 4：两个乘数矩阵在同一网格轴上分片了非缩并维度"
      id: case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis
  - name: "深入理解 TPU 通信原语"
  - subsections:
    - name: "最后一个通信原语：AllToAll"
    - name: "再聊 ReduceScatter"
    - name: "让 matmul 的通信与计算重叠"
  - name: "我们学到了什么？"
  - name: "练习题"
    id: some-problems-to-work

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

## 分片记号与集合通信

把一个 LLM 从 1 颗 TPU/GPU 扩到一万颗，抽象来看做的还是同一件事：同样的数学计算。不同之处在于：**张量塞不进单卡的 HBM 了**，所以不得不把它们拆开。<d-footnote>也值得一提：并行有时不只是因为“放不下”。即使少一点的芯片也能装下，把规模扩到更多芯片也意味着更多 FLOPs/s。比如推理时，有时小拓扑就能装下，但为了降低延迟仍会扩到更大的拓扑；训练时也常常用更多芯片来缩短 step time。</d-footnote>这种拆分（或说划分）我们称为 *sharding* / *partitioning*。规模化的“手艺活”，就是找到一种分片方式，让计算依然高效。

下面是一个二维数组 **A** 分到 4 颗 TPU 上的例子：

{% include figure.liquid path="assets/img/sharding-example.png" class="img-fluid" caption="<b>图：</b> 形状为 <b>A</b>[I, J] 的数组分到 4 个设备上：两维都各自均匀分到 2 个设备，分片方式为 <b>A</b>[I<sub>X</sub>, J<sub>Y</sub>]。每颗 TPU 只持有总内存的 1/4。" %}

注意：分片后的数组依然有同样的*全局/逻辑形状*（比如 `(4, 128)`），但它也有每个设备的*局部形状*（比如 `(2, 64)`）。局部形状才决定了“每颗 TPU 真正握在手里的字节数”（图里每颗 TPU 拿到 1/4）。接下来我们把这套描述推广到任意张量。

### 统一的分片记法

我们用一种“命名轴（named-axis）记法”的变体来描述张量是如何按块分到各个设备上的：假设我们有一个 2D 或 3D 的设备网格（**device mesh**），网格的每个轴都有名字，比如 **X**、**Y**、**Z**。接着我们就可以把“数组的每个逻辑维度”映射到“网格的物理轴”上，来描述数据布局；这个映射就叫一个 **sharding（分片方式）**。

**例子（上图）**：对上面的图，我们有：
* **Mesh（设备网格）：** `Mesh(devices=((0, 1), (2, 3)), axis_names=(‘X', ‘Y'))`，表示 4 颗 TPU 组成 2x2 网格，网格轴名为 $X$ 与 $Y$。
* **Sharding（分片方式）：** $A[I_X, J_Y]$，表示把数组的第一维 $I$ 沿网格轴 $X$ 分片，把第二维 $J$ 沿网格轴 $Y$ 分片。这样每个 shard 只占数组总量的 $1 / (\lvert X\rvert \cdot \lvert Y\rvert)$。

因此我们知道：每个设备持有的局部形状是 $(\lvert I\rvert/2, \lvert J\rvert/2)$，其中 $$\lvert I\rvert$$ 是 **A** 的第一维大小，$$\lvert J\rvert$$ 是第二维大小。

<b markdown=1 style="color: #048affff;">小测验（2D 网格，只沿 1 个维度分片）：</b> 考虑数组 `fp32[1024, 4096]`，分片方式为 $A[I_{XY}, J]$，网格为 `{'X': 8, 'Y': 2}`。每个设备上有多少数据？如果在 H100 上从 HBM 把这份数据读出来大概需要多久（假设每芯片内存带宽 `3.4e12` bytes/s）？

{% details 点此查看答案 %}

$A[I_{XY}, J]$ 表示把第一维 $I$ 同时沿硬件轴 $X$ 与 $Y$ 分片。此时局部形状是 $(\lvert I\rvert /(\lvert X\rvert \cdot \lvert Y\rvert), \lvert J\rvert)$。代入 `fp32[1024, 4096]`，得到局部形状是 `fp32[64, 4096]`。

每张 GPU 上的数据量是 `4 * 64 * 4096 = 1MiB` 字节，从 HBM 读的理论时间大约是 `1e6 / 3.4e12 = 294ns`。当然这实在太小了，实际往往会因为各种开销而明显更慢。

{% enddetails %}

**把分片画出来更直观：** 我们尝试把“2D 数组在 4 个设备上分”的几种典型方式画一画：

{% include figure.liquid path="assets/img/sharding-colored1.png" class="img-fluid img-small" %}

完全复制（*fully replicated*）的矩阵就写作 $A[I, J]$，不带任何下标。这表示每个设备都有一份完整拷贝。

{% include figure.liquid path="assets/img/sharding-colored2.png" class="img-fluid img-small" %}

如果某个逻辑维度被沿某个网格轴分片，我们就在该维度上加一个网格轴下标。例如 $A[I_X, J]$ 表示：逻辑维度 **I** 沿网格轴 **X** 分片，而 **J** 不分片。此时数组在 **Y** 轴上依然是*部分复制（partially replicated）*的。

{% include figure.liquid path="assets/img/sharding-colored3.png" class="img-fluid img-small" %}

$A[I_X, J_Y]$ 表示：逻辑维度 **I** 沿网格轴 **X** 分片，逻辑维度 **J** 沿网格轴 **Y** 分片。

{% include figure.liquid path="assets/img/sharding-colored4.png" class="img-fluid img-small" %}

其他可能性见下图：

{% include figure.liquid path="assets/img/sharding-colored5.png" class="img-fluid" %}

这里 $A[I_{XY}, J]$ 表示把 **X** 与 **Y** 两条网格轴“拼”成一条更长的轴，然后把逻辑维度 **I** 沿这条拼起来的轴分片。多个下标的顺序是有意义的：它描述了在网格上遍历/切分的顺序。

{% include figure.liquid path="assets/img/sharding-colored6.png" class="img-fluid img-small" %}

最后要注意：**同一个网格轴不能同时用于分片张量的多个逻辑维度**。例如 $A[I_X, J_X]$ 是不成立的、禁止的分片。一旦某条网格轴被用来切某个维度，它在某种意义上就“用掉了”。

<b markdown=1 style="color: #57cf57;">小测验：</b> 令 **A** 的形状为 `int8[128, 2048]`，分片方式为 $A[I_{XY}, J]$，网格为 `Mesh({‘X': 2, ‘Y': 8, ‘Z': 2})`（总共 32 个设备）。每个设备上 **A** 占多少内存？所有设备加起来一共占多少内存？

{% details 点此查看答案 %}

**答案：** **A** 在 X 与 Y 上分片，在 Z 上复制。所以每个设备的局部形状是 `int8[128 / (2 * 8), 2048] = int8[8, 2048]`，大小 `8 * 2048 = 16,384` 字节。因为 Z 轴是复制的，而在每个 Z 平面内 X/Y 是完全分片的，所以总共有 2 份完整拷贝（每个 Z 平面一份）。因此总大小是：原数组大小 × Z 份数 = `128 * 2048 * 2 = 512 KiB`。也可以验证：`32` 个设备 × `16,384` 字节/设备 = `512 KiB`。

{% enddetails %}

### 代码里怎么写？

到这里我们一直在讲抽象符号，先稍微看看代码是什么样。JAX 有一套 named sharding 语法，几乎一比一对应我们上面描述的抽象记法。我们会在[第 10 部分](../jax-stuff)更详细地讲；这里只做个快速预告。你也可以在这个 Google Colab 里动手试试：[点这里](https://colab.research.google.com/drive/15cxw66eABwZPG-V4QFmbLfiykPFf_gaP?usp=sharing)，顺便 profile 一下看看 JAX 如何处理不同分片。下面这段代码做了 3 件事：

1. 创建一个 **jax.Mesh**：把 8 颗 TPU 组织成一个 4x2 网格，并把两条轴命名为 ‘X' 与 ‘Y'。
2. 创建矩阵 A 和 B：A 在两维都分片，B 在输出维度上分片。
3. 编译并执行一次简单的矩阵乘法，返回一个分片后的输出。

```py
import jax
import jax.numpy as jnp

# Create our mesh! We're running on a TPU v2-8 4x2 slice with names 'X' and 'Y'.
assert len(jax.devices()) == 8
mesh = jax.make_mesh(axis_shapes=(4, 2), axis_names=('X', 'Y'))

# A little utility function to help define our sharding. A PartitionSpec is our
# sharding (a mapping from axes to names).
def P(*args):
  return jax.NamedSharding(mesh, jax.sharding.PartitionSpec(*args))

# We shard both A and B over the non-contracting dimension and A over the contracting dim.
A = jnp.zeros((8, 2048), dtype=jnp.bfloat16, device=P('X', 'Y'))
B = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, device=P(None, 'Y'))

# We can perform a matmul on these sharded arrays! out_shardings tells us how we want
# the output to be sharded. JAX/XLA handles the rest of the sharding for us.
y = jax.jit(lambda A, B: jnp.einsum('BD,DF->BF', A, B), out_shardings=P('X', 'Y'))(A, B)
```

JAX 很酷的一点是：这些数组“用起来就像没分片一样”。比如 `B.shape` 会返回全局/逻辑形状 `(2048, 8192)`。要看它在每个设备上怎么分片，需要看 `B.addressable_shards`。你可以在这些数组上做各种操作，JAX 会尝试自动推断该如何 broadcast/reshape，并在需要时插入通信。比如上面的例子里，**A** 的局部形状是 `[2, 1024]`，**B** 的局部形状是 `[2048, 4096]`；JAX/XLA 会自动为这次乘法补上必要的跨设备通信。

## 分片数组上的计算

当你的数据分布在很多设备上时，如果还想在它上面做数学运算，那么“数据分片”和“计算分片”会带来哪些额外开销？

这当然取决于你做什么运算：

* 对*逐元素*运算来说，在分布式数组上做计算**几乎没有额外开销**。
* 一旦运算需要跨设备上的元素做交互，事情就复杂了。好消息是：在大多数机器学习里，几乎所有计算都以矩阵乘法的形式出现；而矩阵乘法相对容易分析。

本节剩下的内容都会围绕“分片矩阵怎么乘”。粗略来说，这件事就是：把矩阵的一些分块在网络上搬来搬去，让每个分块该乘的都能乘上、该加的都能加上。**不同的分片方式会触发不同的通信。** 例如 $A[I_X, J] \cdot B[J, K_Y] \to C[I_X, K_Y]$ 不需要任何通信，因为*缩并维度*（contracting dimension，也就是我们真正要对它求和的那一维：J）没有被分片。但如果我们希望输出不分片（例如 $A[I_X, J] \cdot B[J, K_Y] \to C[I, K]$），那就必须用 *AllGather* 把 $A$ 和 $B$（或 $C$）复制到每个设备上。这两种选择的通信代价不同，所以我们需要能算出来并选最便宜的。

{% details 可以把它理解成“分块矩阵乘法”。 %}

理解这件事时，回忆一下“分块矩阵（block matrix）”会很有帮助：也就是“矩阵套矩阵”的写法：

$$\begin{equation}
\begin{pmatrix}
a_{00} & a_{01} & a_{02} & a_{03} \\
a_{10} & a_{11} & a_{12} & a_{13} \\
a_{20} & a_{21} & a_{22} & a_{23} \\
a_{30} & a_{31} & a_{32} & a_{33}
\end{pmatrix}
=
\left(
\begin{matrix}
\begin{bmatrix}
a_{00} & a_{01} \\
a_{10} & a_{11}
\end{bmatrix} \\
\begin{bmatrix}
a_{20} & a_{21} \\
a_{30} & a_{31}
\end{bmatrix}
\end{matrix}
\begin{matrix}
\begin{bmatrix}
a_{02} & a_{03} \\
a_{12} & a_{13}
\end{bmatrix} \\
\begin{bmatrix}
a_{22} & a_{23} \\
a_{32} & a_{33}
\end{bmatrix}
\end{matrix}
\right)
=
\begin{pmatrix}
\mathbf{A_{00}} & \mathbf{A_{01}} \\
\mathbf{A_{10}} & \mathbf{A_{11}}
\end{pmatrix}
\end{equation}$$

矩阵乘法有个很好的性质：当乘数矩阵用分块形式写出来时，结果也能用“分块 matmul”按标准规则写出来：

$$\begin{equation}
\begin{pmatrix}
A_{00} & A_{01} \\
A_{10} & A_{11}
\end{pmatrix}
\cdot
\begin{pmatrix}
B_{00} & B_{01} \\
B_{10} & B_{11}
\end{pmatrix}
=
\begin{pmatrix}
A_{00}B_{00} + A_{01}B_{10} & A_{00}B_{01} + A_{01}B_{11} \\
A_{10}B_{00} + A_{11}B_{10} & A_{10}B_{01} + A_{11}B_{11}
\end{pmatrix}
\end{equation}$$

这意味着：实现分布式矩阵乘法，归根到底就是把这些分片分块在网络上搬到合适的位置，对每个块做*本地*矩阵乘法，再把结果加起来。**真正的问题是：应该加什么通信？通信到底有多贵？**

{% enddetails %}

好在我们可以把所有可能的分片乘法归纳成 4 个核心情形，每个情形都有一条“需要补什么通信”的规则：
1. **[案例 1](#case-1-neither-multiplicand-has-a-sharded-contracting-dimension)：** 缩并维度没有被分片。_可以直接本地相乘，不需要通信。_
2. **[案例 2](#case-2-one-multiplicand-has-a-sharded-contracting-dimension)：** 只有一个输入在缩并维度上分片。_通常先把被分片的输入沿缩并维度 AllGather。_
3. **[案例 3](#case-3-both-multiplicands-have-sharded-contracting-dimensions)：** 两个输入都在缩并维度上分片。_先本地相乘得到“部分和”，再把结果 AllReduce。_
4. **[案例 4](#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis)：** 两个输入在同一网格轴上分片了非缩并维度。_必须先 AllGather 其中一个输入，否则没法继续。_

你可以把这些当成“要背的规则”，但更有价值的是理解它们为什么成立、代价是多少。下面我们逐个拆开讲。

### 案例 1：两个乘数矩阵的缩并维度都没分片 {#case-1-neither-multiplicand-has-a-sharded-contracting-dimension}

**引理：** 分片矩阵相乘时，只要缩并维度没有分片、并且两个矩阵没有在同一网格轴上分片同一个“非缩并维度”，那么计算就是合法的，输出也会自然继承输入的分片方式。比如下面这个完全不需要通信：

$$\begin{equation*}
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow \mathbf{C}[I_X, K_Y]
\end{equation*}$$

它的输出会同时沿硬件轴 X 与 Y 分片。试着想想为什么：本质上，这个计算对分片是“无感”的——每个设备手里都有自己那一段要参与缩并求和的局部块，乘完本地就能把那一段求出来。下列这些情况都成立，并且都遵守这个规则：

$$\begin{align*}
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow &\ \mathbf{C}[I, K] \\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K] \rightarrow &\ \mathbf{C}[I_X, K]\\
\mathbf{A}[I, J] \cdot \mathbf{B}[J, K_Y] \rightarrow &\ \mathbf{C}[I, K_Y]\\
\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow &\ \mathbf{C}[I_X, K_Y]
\end{align*}$$

因为 **A** 与 **B** 的缩并维度 **J** 都没分片，我们只需要做本地的“分块矩阵乘”，结果就已经按期望的方式分片好了。当两个乘数矩阵在同一网格轴上分片了各自的非缩并维度时，这就不再成立（原因见后面的[非法分片](#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis)）。

### 案例 2：只有一个乘数矩阵的缩并维度被分片 {#case-2-one-multiplicand-has-a-sharded-contracting-dimension}

考虑一种情况：输入 **A** 在缩并维度 **J** 上被分片，而 **B** 是完全复制的：

$$\mathbf{A}[I, J_X] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

我们不能直接把本地的 **A** 与 **B** 块相乘，因为我们需要对 **A** 的整个缩并维度求和，而它被沿 X 轴拆开了。典型做法是先把 **A** 沿 X 做一次 **AllGather**，让每个设备都有一份完整的 **A**，然后再与 **B** 相乘：

$$\textbf{AllGather}_X[I, J_X] \rightarrow \mathbf{A}[I, J]$$

$$\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

这样真正的乘法就能在每个设备上完整独立地做完。

<p markdown=1 class="takeaway">**要点：**当矩阵乘法的某个输入在缩并维度上分片时，通常先把它 AllGather（让缩并维度不再分片），再做本地 matmul。</p>

注意：当 **B** 没有沿 X 分片时，另一种策略是先做本地的“局部缩并”（得到分片的部分和），再把这些部分和做一次求和（例如 *AllReduce*）。在某些情况下这会更快。见下面[问题 4](#some-problems-to-work)。

**AllGather 是什么？** AllGather 是我们要讨论的第一个核心 [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface) 通信原语。AllGather 会**消除某条轴上的分片**：把分散在各个设备上的 shards 重新拼起来，并把拼好的结果复制到该轴上的*每个*设备上。用上面的记法来说，AllGather 作用就是“去掉一个下标”，例如

$$\textbf{AllGather}_{XY}(A[I_{XY}, J]) \rightarrow A[I, J]$$

并不需要把一个维度的所有下标都去掉，例如 $$A[I_{XY}, J] \rightarrow A[I_Y, J]$$ 也是 AllGather，只是它只沿一个网格轴 gather。还要注意：AllGather 也常用于去掉*非缩并维度*的分片，例如下面这个乘法：

$$A[I_X, J] \cdot B[J, K] \rightarrow C[I, K]$$

我们既可以一开始 AllGather **A** 来消除输入分片，也可以先做分片乘法，再对结果 **C** 做 AllGather。

**AllGather 具体怎么做？** 在单条 TPU 轴上（一个 ring）做 1D AllGather，基本就是让每个 TPU 把自己的 shard 沿 ring 传递，直到每个设备都拿到一份完整拷贝。<d-footnote>GPU 的 AllGather 也可以这么做：把节点内的 GPU 按某个顺序串成一个 ring，然后按这个顺序传块。</d-footnote>动画如下：

{% include figure.liquid path="assets/img/all-gather.gif" caption="<b>图：</b> 8 个 TPU/GPU 设备上做 AllGather 的示意动画：每个设备从 1/8 的分片开始，最后都得到完整数组。" %}

AllGather 可以只沿一个方向传，也可以双向传（上图展示了双向）。如果单向，每个 TPU 会把大小为 $\text{bytes}/N$ 的块沿 ring 传 $N-1$ 次 hop；如果双向，那么 hop 数是 $\lfloor N/2 \rfloor$，每次 hop 的数据量是 $2\cdot \text{bytes}/N$。

**AllGather 要多久？** 以双向 AllGather 为例。令 $$V$$ 为数组字节数，$X$ 为缩并维度上的分片数。根据上图，每个 hop 在两个方向各发送 $V/\lvert X\rvert$ 字节，因此每 hop 的时间是

$$T_{hop} = \frac{2 \cdot V}{\lvert X \rvert \cdot W_\text{ici}}$$

其中 $W_\text{ici}$ 是 **双向** ICI 带宽。<d-footnote>分子上的 2 来自“使用双向带宽”的记账方式：我们每个方向发送 $V/X$，合起来就是 $2V/X$。</d-footnote>要让数据覆盖到 ring 上所有 TPU，需要大约 $\lvert X\rvert/2$ 次 hop<d-footnote>严格说是 $\lfloor X/2 \rfloor$。</d-footnote>，因此总通信时间是

$$T_{total} = \frac{2 \cdot V \cdot X}{2 \cdot X \cdot W_\text{ici}}$$

也就是

$$T_{total} = \frac{V}{W_\text{ici}}$$

注意这个结果**不依赖 $X$！** 这很有意思：尽管 TPU 是“局部互联”，但只要你在吞吐受限（throughput-bound）的 regime，连接的局部性不会改变总时间；你最终就是被每条链路的带宽卡住。

<p markdown=1 class="takeaway">**要点：**在吞吐受限的前提下，AllGather（以及 ReduceScatter、AllReduce）的通信时间只与数据量与可用带宽有关，而与分片设备数无关！</p>

**关于 ICI 延迟的一点提醒：** ICI 的每次 hop 都有一个与数据量无关的固定开销（通常约 1us）。当数组很小、每个 hop 的“带宽时间”小于 1us 时，就会进入“延迟受限（latency-bound）”的 regime，此时耗时就会依赖于 $X$ 了。

{% details 推导细节点这里。 %}

令 $$T_\text{min}$$ 为单次 hop 的最小时间，那么

$$T_{hop} = \max \left[ T_{min}, \frac{2 \cdot V}{X \cdot W_\text{ici}} \right]$$

$$T_{total} = \max \left[ \frac{T_{min} \cdot X}{2}, \frac{V}{W_\text{ici}} \right]$$

因为我们做了 $X/2$ 次 hop。对大规模归约/gather，我们通常稳稳处在带宽受限区间：数据量大到 hop 开销可忽略。但对小数组（例如采样时），hop 开销不可忽略，此时 ICI 带宽并不重要，瓶颈纯粹是延迟。换句话说：对某个具体 TPU，例如 TPU v5e，若单向 ICI 带宽是 `4.5e10` bytes/s，那么发送任何小于 `4.5e10 * 1e-6 = 45kB` 的 buffer 都会是延迟受限。

{% enddetails %}

下面是在 TPU v5e 8x16 slice 上测到的 AllGather 带宽：数组沿 16 这一轴分片，因此有完整的双向 ring。

{% include figure.liquid path="assets/img/all-gather-bandwidth.png" class="img-small" caption="<b>图：</b> TPU v5e 上 AllGather 的实测带宽与估计链路带宽。橙色曲线是实际 AllGather 的 bytes/s；蓝色曲线是按 collective 的开销反推出来的单向链路带宽。" %}

注意我们不仅能达到标称峰值带宽（`4.5e10`）的约 95%，而且在数组大小约 10MB 时就开始接近峰值。因为是 16 路分片，这对应每设备约 625kB（*顺带一提：这比 GPU 好很多*）。

**如果 AllGather 跨多个轴呢？** 当我们跨多个轴 gather 时，就相当于有多个 ICI 维度可以并行使用。例如 AllGather<sub>XY</sub>([B, D<sub>XY</sub>]) 同时在两条网格轴上做 gather，可用带宽会按轴数 $N_\text{axes}$ 成比例增加。

考虑延迟之后，一个更通用的规则是：

$$T_{total} = \max \left[ \frac{T_{min} \cdot \sum_{i} |X_i|}{2}, \frac{V}{W_\text{ici} \cdot N_\text{axes}} \right]$$

其中 $$\sum_i \lvert X_i \rvert / 2$$ 是 TPU 网格中最长路径的长度。

<b markdown=1 style="color:rgb(144, 92, 255);">小测验 2（AllGather 时间）：</b> 用[第 2 部分](../tpus)里的数字估算：在 TPU v5e 上、2D 网格 `{'X': 8, 'Y': 4}`，做 AllGather<sub>Y</sub>([E<sub>Y</sub>, F]) → [E, F] 需要多久？取 $$E=2048$$、$$F=8192$$、bfloat16。再问：如果 $$E=256, F=256$$ 呢？

{% details 点此查看答案 %}

**答案：** 先算几个基本量：

1) TPU v5e 每条轴的单向 ICI 带宽是 4.5e10 bytes/s，一共 2 条轴。
2) 对 (1) 的 bfloat16，$A[E_Y, F]$ 表示每个设备持有 bfloat16[512, 8192]，大小是 `512 * 8192 * 2 = 8.4MB`。全数组大小是 `2048 * 8192 * 2 = 34MB`。

*对 (1)*，如果按上面的公式估算，由于只在一条轴上 AllGather，得到 $T_{\text{comms}} = \text{34e6} / \text{9e10} = \text{377us}$。检查是否延迟受限：Y 轴大小为 4，最多 3 次 hop，延迟下界大约 3us，显然离得很远，因此不是延迟受限。不过 TPU v5e 只有当某条轴大小为 16 时才有 wraparound，所以这里 *实际上不能做完整的双向 AllGather*。边缘数据要传 3 次 hop 才能到另一边，因此理论上更像 $T_{\text{comms}} = 3 * \text{8.4e6} / \text{4.5e10} = 560\mu s$。[**这里**](https://imgur.com/a/RkvpRGQ) 是 [这个 Colab](https://colab.research.google.com/drive/15tDZMfNqm2vJjvSzw5VC9qtSwc5td-oV?usp=sharing) 的一个实际 profile，测到 $680 \mu s$，也合理（很难做到 100% 理论带宽）。

*对 (2)*，每个 shard 大小是 `64 * 256 * 2 = 32kB`。带宽时间 `32e3 / 4.5e10 = 0.7us`，因此处于延迟受限。因为有 3 hop，大约需要 `3 * 1us = 3us`；[实际更接近 8us。](https://imgur.com/a/HZLQmYs)

{% enddetails %}

<p markdown=1 class="takeaway">**补充：**当我们写一个 2D 网格，比如 `{'X': 16, 'Y': 4}` 时，并不要求每条轴必须对应某条固定的“硬件轴”。例如它也可能描述一个 4x4x4 的 TPU v5p 立方体，其中两条轴都映射到了硬件的 $X$ 方向。这一点会在我们后面讨论“多轴数据并行”时派上用场。</p>

### 案例 3：两个乘数矩阵的缩并维度都被分片 {#case-3-both-multiplicands-have-sharded-contracting-dimensions}

第三个基本情形是：两个乘数矩阵都在缩并维度上分片，而且沿着同一条网格轴分片：

$$\textbf{A}[I, J_X] \cdot \textbf{B}[J_X, K] \rightarrow C[I, K]$$

这时至少“本地分块 matmul”是做得了的，因为两边都持有相同那一段缩并索引。但每个设备算出来的只是最终结果的*部分和*：X 轴上不同设备会得到不同的部分和，因此运算还没有真正完成。这个情况太常见了，我们专门扩展记法来标注它：

$$\textbf{A}[I, J_X] \cdot_\text{LOCAL} \textbf{B}[J_X, K] \rightarrow C[I, K] \{\ U_X \}$$

这里的 **{ U<sub>X</sub> }** 读作“沿 X 网格轴**未归约（unreduced）**”。它表示这个结果还欠一个最终求和；而 $\cdot_\text{LOCAL}$ 表示我们只做本地计算，先把结果留在“未归约”状态。

这可以从矩阵乘法与外积的关系看出来：

$$A \cdot B = \sum_{i=1}^{P} \underbrace{A_{:,i} \otimes B_{i,:}}_{\in \mathbb{R}^{n \times m}}$$

其中 ⊗ 是外积。如果 X 轴上的第 **i** 个 TPU 持有 **A** 的第 i 列和 **B** 的第 i 行，那么它可以本地算出 $$A_{:,i} \otimes B_{i,:} \in \mathbb{R}_{n\times m}$$。这个矩阵的每个元素，都是 **A • B** 对应位置求和里的第 i 项。要得到完整 **A • B**，我们还需要对 **P** 求和；而我们把这条求和维度分片到了网格轴 **X** 上，所以必须把 X 轴上的部分和再加起来。这一结论用“分块（shard）”写法同样成立：对每个输出 shard，我们都需要把它在 X 轴上的部分和加完。

为此我们可以沿 **X** 做一次完整 **AllReduce**：

$$\begin{align*}
A[I, J_X] \cdot_\text{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\
\textbf{AllReduce}_X C[I, K] \{ U_X \} \rightarrow &\ C[I, K]
\end{align*}$$

AllReduce 会消除部分和：让轴上的*每个*设备都得到同一份“完全求和后”的结果。AllReduce 是我们在这一节要讲的若干通信原语之一：我们已经见过 AllGather，接下来还会见到 ReduceScatter 与 AllToAll。AllReduce 的作用对象是一条带有未归约（部分和）后缀的轴；它通过在这条轴上交换 shards 并累加来完成求和。它的签名是：

$$\textbf{AllReduce}_Y A[I_X, J] \{U_Y\} \rightarrow A[I_X, J]$$

也就是去掉 $\\{U_Y\\}$ 后缀，但其他不变。

**AllReduce 有多贵？** 一个直观模型是：每个设备把自己的 shard 发给邻居，同时把收到的 shards 都加进来。显然这比 AllGather 更贵，因为每次传的“shard”形状与整个数组一样大。通常 **AllReduce 的代价约等于 AllGather 的 2 倍**。一种理解方式是：AllReduce 可以分解成两个原语的组合：先 **ReduceScatter**，再 **AllGather**。ReduceScatter 和 AllReduce 一样会把部分和“求完”，但它会把结果“散射”（分片）到某个维度上；随后 AllGather 再把这些分片重新拼回去，让逻辑维度沿该物理轴不再分片。

$$\begin{align*}
\textbf{ReduceScatter}_{Y,J} : A[I_X,J] \{U_Y\} \rightarrow &\ A[I_X, J_Y] \\
\textbf{AllGather}_Y : A[I_X, J_Y] \rightarrow &\ A[I_X, J]
\end{align*}$$

**ReduceScatter 又是什么？** AllGather 是“把分片拼回去”（去掉下标）；ReduceScatter 则是“把部分和求完然后再分片”（去掉未归约后缀，并在另一个逻辑维度上加下标）。例如 $X[F]\\{U_Y\\} \to X[F_Y]$。下图展示了它的做法：它与 AllGather 很像，但区别在于——不是把每个 shard 都保留下来，而是把它们加起来。因此（不算做求和本身的时间）它的通信延迟大致与 AllGather 相同。

{% include figure.liquid path="assets/img/reduce-scatter.gif" class="img-fluid" %}

每个 hop 的通信时间就是“每 shard 的字节数 $V/Y$”除以带宽 $W_\text{ici}$，与 AllGather 相同，因此

$$T_{\text{comms per AllGather or ReduceScatter}} = \frac{V}{W_\text{ici}}$$

$$T_{\text{comms per AllReduce}} = 2 \cdot \frac{V}{W_\text{ici}}$$

其中 $$W_\text{ici}$$ 是双向带宽（前提是该轴上有完整 ring 可用）。

### 案例 4：两个乘数矩阵在同一网格轴上分片了非缩并维度 {#case-4-both-multiplicands-have-a-non-contracting-dimension-sharded-along-the-same-axis}

对一个张量来说，每条网格轴最多只能出现一次。按前面几条规则推导时，有时会出现违反这条约束的情况，例如：

$$A[I_X, J] \cdot B[J, K_X] \rightarrow C[I_X, K_X]$$

这在语义上是不对的：沿 X 轴的某个 shard（比如第 **i** 个设备）只会得到 **C** 的第 **(i,i)** 个分块，也就是结果矩阵的对角块。光靠所有 shards，连非对角块都“算不出来”，因此这种分片是不允许的。

解决办法就是：先对某些维度做 AllGather。这里有两种对称选择：

$$\begin{align*}
\textbf{AllGather}_X A[I_X, J] \rightarrow &\ A[I, J] \\
A[I, J] \cdot B[J, K_X] \rightarrow &\ C[I, K_X]
\end{align*}$$

或者

$$\begin{align*}
\textbf{AllGather}_X B[J, K_X] \rightarrow &\ B[J, K] \\
A[I_X, J] \cdot B[J, K] \rightarrow &\ C[I_X, K]
\end{align*}$$

无论哪种，结果的形状里都只会出现一次 **X**。到底选哪一种，取决于后续算子更需要什么分片布局。

## 深入理解 TPU 通信原语

上面 4 种情形已经引入了几种“核心通信原语”，它们是分片矩阵乘法的基本积木：

1. **AllGather：** 去掉一个分片下标，把 shards 收集并在该轴上复制。
2. **ReduceScatter：** 通过沿某个轴求和来去掉 “未归约” 后缀，并让数组沿另一个轴分片（添加下标）。
3. **AllReduce：** 去掉 “未归约” 后缀，但不引入新的分片（本质上是 ReduceScatter + AllGather 的组合）。

还有一个在 MoE（Mixture of Experts）等场景里经常出现的核心原语：**AllToAll**。

### 最后一个通信原语：AllToAll

AllToAll 在“分片矩阵乘法的四种基本情形”里不算自然出现，但在实践中非常常见；更准确说，它对应一种特殊的*分片转置（sharded transposition）*或 resharding 操作，例如：

$$\textbf{AllToAll}_{X, J} A[I_X, J] \rightarrow A[I, J_X]$$

AllToAll 通常用于“在两个不兼容的数据布局之间做重排”。它在分片的 MoE 模型里尤其常见。你可以把 AllToAll 理解为：**把一个下标从一个维度“挪到”另一个维度**。因为它不需要像 AllGather 那样把每个 shard 的完整数据复制到 ring 的每个设备上，所以它其实比 AllGather 更便宜（双向 ring 下大约便宜 1/4）。<d-footnote>对偶数大小的双向 ring：每个设备向右发送 $(N/2 + (N/2-1) + … + 1)$ 个小块，向左发送 $((N/2-1) + … + 1)$ 个小块，总计 $= 0.5 \cdot (N / 2) \cdot (N/2 + 1) + 0.5 \cdot (N / 2) \cdot (N/2 - 1) = N^2/4$ 个小块。每个小块（也就是“shard 的 shard”）大小是 $\text{bytes} / N^2$，因此每设备的总开销是 $(\text{bytes} / N^2) \cdot N^2 / 4 = \text{bytes} / 4$。因为总带宽随设备数增长，这个结果也会相应扩展。</d-footnote>

{% include figure.liquid path="assets/img/all-to-all.gif" class="img-fluid" %}

把它推广到 ND AllToAll：在 AxBxC 网格上，对一个大小为 $V$ 字节的数组，整体开销是

$$T_\text{comms per AllToAll} = \frac{V \cdot \max(A, B, C, ...)}{4 \cdot N \cdot W_\text{ici}}$$

其中 $W_\text{ici}$ 仍然是双向 ICI 带宽。对 1D 网格，这会变成 $V/(4\cdot W_\text{ici})$，也就是 AllGather 的 1/4。对 2D 网格，开销会随着最短轴的增大而下降。

*题外话：如果你想要一个“拍脑袋但能算”的推导，可以从 1D 环面 $\mathbb{Z}/N\mathbb{Z}$ 开始：随机挑一个源点和目标点，它们平均相距 N/4 hop，因此代价大概是 $(V\cdot N)/(4\cdot N)$。推广到 ND 环面，每条轴大致独立；每个节点有 $1/N$ 的字节数，平均要把自己的数据搬 $\max(A,B,C,\ldots)/4$ 个 hop。*

### 再聊 ReduceScatter

ReduceScatter 比它看起来更“基础”，因为它其实是 AllGather 的导数（反过来也是）。也就是说，如果前向是：

$$\textbf{AllGather}_X A[I_X] \rightarrow A[I]$$

那么反向里，我们会对反向导数 **A'** 做 ReduceScatter（一般每个 shard 上的 **A'** 不一样），得到分片后的 **A'**：

$$\textbf{ReduceScatter}_X A'[I] \{ U_X \} \rightarrow A'[I_X]$$

同理，前向如果有 $$\text{ReduceScatter}_X(A[I] \{U_X\}) \to A[I_X]$$，那反向就会有 $$\text{AllGather}_{X}(A'[I_X]) \to A'[I]$$。

{% details 如果你想看“为什么 AllGather 与 ReduceScatter 互为导数”，点这里。 %}

这源于一个事实：从线性算子的角度看，broadcast 与 reduce 互为转置；而 AllGather 与 ReduceScatter 分别是 broadcast 与 reduce 的外积（也叫 [Kronecker product](https://en.wikipedia.org/wiki/Kronecker_product)）。更具体地说：令 $x \in \mathbb{R}^n$，设备数为 $p \in \mathbb{N}$，并令 $u=(1,\ldots,1)\in\mathbb{R}^p$。我们可以这样定义 broadcast 与 reduce（也符合直觉）：

$$
\begin{align*}
\text{broadcast} &: \mathbb{R}^n \rightarrow \mathbb{R}^{p n} \\
\text{broadcast} &= u \otimes \mathbf{I}_n \\
\text{reduce} &: \mathbb{R}^{p n} \rightarrow \mathbb{R}^n \\
\text{reduce} &= u^T \otimes \mathbf{I}_n
\end{align*}
$$

举个例子：$n=1$、$p=2$。若 $x=(7)$，则 $$\text{broadcast}(x) = \left(\begin{pmatrix} 1 \\ 1 \end{pmatrix} \otimes \begin{pmatrix} 1 \end{pmatrix}\right) x = \begin{pmatrix} 1 \\ 1 \end{pmatrix} x = \begin{pmatrix}  7\\  7  \end{pmatrix} \in \mathbb{R}^{p n}$$。这正是把 $\mathbb{R}^n$ 的向量 broadcast 到 $\mathbb{R}^{pn}$。再令 $y=(8,9)$，则 $$\text{reduce}(y) = \left(\begin{pmatrix} 1 & 1 \end{pmatrix} \otimes \begin{pmatrix} 1\end{pmatrix}\right) y = \begin{pmatrix} 1 & 1  \end{pmatrix} \begin{pmatrix}  8 \\ 9  \end{pmatrix} = \begin{pmatrix}   17    \end{pmatrix}$$。也符合“把 $\mathbb{R}^{pn}$ reduce 到 $\mathbb{R}^n$”。由于对任意矩阵 $A,B$ 都有 $(A\otimes B)^T = A^T\otimes B^T$，我们可得 $\text{reduce} = \text{broadcast}^T$。据此可以把 AllGather 与 ReduceScatter 写成下面的外积：

$$
\begin{align*}
\text{AllGather} &: \mathbb{R}^{p n} \rightarrow \mathbb{R}^{p^2 n} \\
\text{AllGather} &= \text{broadcast} \otimes \mathbf{I}_p \\
\text{ReduceScatter} &= \mathbb{R}^{p^2 n} \rightarrow \mathbb{R}^{p n} \\
\text{ReduceScatter} &= \text{reduce} \otimes \mathbf{I}_p
\end{align*}
$$

这里我们把 $\mathbb{R}^{p^2 n}$ 看作 $\mathbb{R}^{p \times p n}$：也就是每个设备对应一个 $\mathbb{R}^{pn}$ 向量。建议你用更小的例子玩一玩（比如 $n=2$、$p=3$），看看这些算子对应的矩阵长什么样。用同样的转置性质，我们得到 $\text{AllGather}^T = \text{ReduceScatter}$，当然也有 $\text{ReduceScatter}^T = \text{AllGather}$。这个转置关系会在反向传播里出现：如果 $y=Ax$（$A$ 是 AllGather/ReduceScatter 这类线性算子），那么反向时从 $\frac{\partial L}{\partial y}$ 得到 $\frac{\partial L}{\partial x}$ 的公式就是 $\frac{\partial L}{\partial x} = A^T \frac{\partial L}{\partial y}$。这也解释了“ AllGather 的导数是 ReduceScatter，反之亦然”。

{% enddetails %}

把 AllReduce 拆成 AllGather + ReduceScatter 还有个方便之处：我们可以把最后那次 AllGather 延后到某个更合适的时机。很多时候我们并不想立刻付出代价，把完整的矩阵乘积在所有设备上都拼成一份复制品；我们更希望在“两个输入都在缩并维度上分片”的情况下仍尽量保持分片状态：

$$A[I, J_X] \cdot B[J_X, K] \rightarrow C[I, K_X]$$

此时，我们也可以用 ReduceScatter 来替代 AllReduce，并在未来某个时刻再选择性地 AllGather：

$$\begin{align*}
A[I, J_X] \cdot_{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\
\textbf{ReduceScatter}_{X,K} C[I, K] \{ U_X \} \rightarrow &\ C[I, K_X]
\end{align*}$$

注意：ReduceScatter 会*引入*一个新的分片维度，因此这里自然就有“沿 **I** 分片还是沿 **K** 分片”的自由度。实际选择通常由更大的建模上下文决定（很多时候是被迫的）。这也是我们用 **ReduceScatter<sub>X,K</sub>** 这种写法来明确“引入分片的逻辑维度”的原因。

### 让 matmul 的通信与计算重叠

正如我们在[第 1 部分](../roofline)讨论的：只要通信足够快，我们通常可以把通信与一些有用的计算重叠起来。本节的这些 collectives 一般都可以与矩阵乘法本身的计算重叠，但实现并不简单。常用的算法叫 **collective matmul**，最早由 [Wang 等人](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959) 描述。下面是一个简化动画，展示如何实现这种重叠：

{% include figure.liquid path="assets/img/ag_matmul.gif" caption="<b>图：</b> 把一次分片矩阵-向量乘法与随后的 AllReduce（上面的案例 3）做重叠的示意动画。完整的 matmul 可以看作由多个矩阵-向量乘法组成。" %}

直觉上讲：你可以在计算某个分块的 matmul 的同时，启动前一个分块的 ring reduction。有时还可以沿 batch 维或输入维进一步分块。我们会在[第 10 部分](../jax-stuff)给出一个简单的 JAX 实现；[Mosaic 文档](https://docs.jax.dev/en/latest/pallas/gpu/collective_matmul.html) 也给了 GPU 上的不错例子。建议你有空自己实现一版，会很有收获。

## 我们学到了什么？

* 一个数组的分片由两部分共同决定：**Mesh**（设备网格，给物理硬件轴命名）以及 **Sharding**（把网格轴名分配给数组的逻辑维度）。
  * 例如 **A**[I<sub>XY</sub>, J] 描述了抽象数组 **A**：它的第一维沿网格轴 X 与 Y 分片。配合 Mesh(mesh_shape=(4, 8), axis_names=('X', 'Y')) 或简写 Mesh({'X': 4, 'Y': 8})，就表示第一维被 32 路分片。

* **分片数组的运算在大多数情况下与未分片完全一样，除非你在“被分片的缩并维度”上做 contraction。** 一旦缩并维度被分片，就必须引入通信。我们把它归纳为四种情况：

  1. *缩并维度未分片*：不需要通信。
  2. *只有一个输入在缩并维度上分片*（或两边缩并维度分到不同轴上）：先对某个输入做 AllGather，再计算。
  3. *两个输入在缩并维度上以相同方式分片*：先本地计算 shards，再做 AllReduce 或 ReduceScatter。
  4. *两个输入在同一网格轴上分片了非缩并维度*：必须先 AllGather 其中一个输入。

* TPU 上大致有 **4 个核心通信原语**：
  1. AllGather: $[A_X, B] \to [A, B]$
  2. ReduceScatter: $[A, B] \\{U_X\\} \to [A_X, B]$
  3. AllToAll: $[A, B_X] \to [A_X, B]$
  4. AllReduce: $[A_X, B]\\{U_Y\\} \to [A_X, B]$（严格说不是原语，而是 ReduceScatter + AllGather）

{% include figure.liquid path="assets/img/all-collectives.png" class="img-fluid" %}

* 这些操作的成本与延迟（只要处在带宽受限区间）**不依赖轴的长度**，而只取决于输入数据量与链路带宽。对单向 AllGather/ReduceScatter：

$$T_{\text{comm per AllGather or ReduceScatter}} = \frac{\text{Data volume}}{\text{bandwidth}} \cdot \frac{\text{Axis} - 1}{\text{Axis}}
\longrightarrow \frac{\text{Data volume}}{\text{bandwidth (bidirectional)}}$$

* AllReduce = ReduceScatter + AllGather，因此成本约为上式的 2 倍。AllToAll 只需要把 shards 在 ring 上“传一部分路”，因此在双向 ring 下它约为 AllGather 的 1/4。总结如下：

| 操作              | 含义                                                                                                      | 记法                             | 运行时间                                          |
| :---------------- | :-------------------------------------------------------------------------------------------------------- | :------------------------------- | :----------------------------------------------- |
| **AllGather**     | 沿某条轴收集一个分片数组的所有 shards，去掉一个下标。                                                      | $[A_X, B] \to [A, B]$            | bytes / (双向 ICI 带宽 * 轴数)                    |
| **ReduceScatter** | 沿某条轴把部分和求完，并沿另一条轴分片（添加下标）。                                                       | $[A, B] \\{U_X\\} \to [A_X, B]$  | 与 AllGather 相同                                |
| **AllReduce**     | 沿某条轴把部分和求完，去掉 { U<sub>x</sub> }。等价于 AllGather + ReduceScatter。                          | $[A_X, B]\\{U_Y\\} \to [A_X, B]$ | 2 * AllGather                                    |
| **AllToAll**      | 沿某条轴 gather（复制）一个维度，并把另一维沿该轴分片（“搬移下标”）。                                       | $[A, B_X] \to [A_X, B]$          | 在双向 ring 下约为 AllGather / 4                 |

## 练习题 {#some-problems-to-work}

*下面这些练习题都基于本节内容。我们暂时不会把所有答案都写全；有空会补更多。*

**问题 1（复制与分片的开销）：** 一个数组按 $A[I_X, J, K, \ldots]$ 分片（只沿 $X$ 分片），网格为 `Mesh({'X': 4, 'Y': 8, 'Z': 2})`。问：所有芯片上的总字节数与“单份数组拷贝”的大小之比是多少？

{% details 点此查看答案 %}

数组只沿 X 分片（大小 4），因此每个 shard 大小是 $\text{sizeof}(A)/4$。同时它在 Y 和 Z 上是复制的，因此总大小是 $Y \cdot Z \cdot \text{sizeof}(A)$。所以“总大小 / 单份大小”的比值是 $Y\cdot Z = 16$。

{% enddetails %}

**问题 2（AllGather 延迟）：** 在 TPU v4p 的 4x4x4 slice 上、网格 `Mesh({'X': 4, 'Y': 4, 'Z': 4})`，如果 $B=1024$、$D=4096$（bfloat16），那么 $\text{AllGather}_X([B_X, D_Y])$ 应该需要多久？那么 $$\text{AllGather}_{XY}([B_X, D_Y])$$ 呢？以及 $$\text{AllReduce}_Z([B_X, D_Y] \{U_Z \})$$ 呢？

{% details 点此查看答案 %}

我们有完整 `4x4x4` 立方体，所以所有轴上都有 wraparound link，可用双向带宽 9e10。

1. 因为只沿一个轴 gather，且另一维被分片，所以等效上是在一个维度上 gather $2BD/Y$ 字节。*如果你只看 Y 轴上的某个 shard，那么沿 X 做 AllGather 就像对“只有 1/Y 字节数的未分片数组”做 AllGather。* TPU v4p 的双向 ICI 带宽是 9e10，因此耗时 $2BD / (\text{9e10} \cdot Y) = 2 \cdot 1024 \cdot 4096 / (\text{9e10} \cdot 4) = 23 \mu s$。

2. 带宽翻倍（两轴），但这次 gather 的是完整数组，所以 `T = 2BD / (2 * W) = 2*1024*4096 / (2 * 9e10) = 46us`。远大于延迟下界 4us（1us/ hop），因此不是延迟受限。

3. AllReduce 约为 AllGather 的 2 倍。每个 shard 大小是 $2BD/(X\cdot Y)$，因此代价约为 $4BD/(X\cdot Y\cdot W)$，也就是 `4 * 1024 * 4096 / (16 * 9e10) = 11.6us`。

{% enddetails %}

**问题 3（延迟受限的 AllGather）：** 假设我们在做 $\text{AllGather}_X([B_X])$，但 $B$ 很小（比如 128）。在 TPU v4p 的 4x4x4 slice 上、网格 `Mesh({'X': 4, 'Y': 4, 'Z': 4})`、bfloat16，这大概需要多久？*提示：你很可能处在延迟受限。*

{% details 点此查看答案 %}

bfloat16 数组总共只有 256 字节，每个设备只有 64 字节。TPU v4p 的轴大小为 4，有 wraparound，因此可以双向发送。单向带宽 `4.5e10` 下，带宽时间 `64/4.5e10 ~ 0`，明显是延迟受限。数 hop：完整 gather 只需要 2 hop，因此大约 2us 是个合理估计。

{% enddetails %}

**问题 4（matmul 的两种策略）：** 要做 $X[B, D] \cdot_D Y[D_X, F] \to Z[B, F]$，本节建议先做 $\text{AllGather}_X(Y[D_X, F])$，把矩阵复制全后再乘（案例 2，*策略 1*）。另一种策略是：先用分片矩阵做本地乘法 $X[B, D_X] \cdot_D Y[D_X, F] \to Z[B, F] \\{U_X\\}$（案例 3，*策略 2*），再 $\text{AllReduce}_X(Z[B, F] \\{ U_X\\})$。问：两种策略分别做了多少 FLOPs 与多少通信？哪个更好，为什么？

{% details 点此查看答案 %}

先看基线（*策略 1*）：AllGather 的代价是 $2DF/W_\text{ici}$。得到复制后的矩阵后，每个 TPU 都要做完整的 matmul，因此计算时间是 $2BDF/C$（$C$ 为单芯片 FLOPs/s）。于是

$$T_\text{total (Strategy 1)} = \max\left(\frac{2BDF}{C}, \frac{2DF}{W_\text{ici}}\right)$$

策略 2 的做法是：对 $2BF$ 字节做 AllReduce，代价 $4BF/W_\text{ici}$；同时由于计算被分片了，FLOPs 变为 $1/X$。因此每芯片做 $2\cdot B\cdot D\cdot F/X$ FLOPs，而 AllReduce 通信量是 bfloat16 的 $$2\cdot 2 \cdot B \cdot F$$ 字节。总时间近似为

$$T_\text{total} = \max\left(\frac{2BDF}{X \cdot C}, \frac{4BF}{W_\text{ici}}\right)$$

关键是比较谁更大。策略 2 在 $D/(X\cdot C) > 2/W_\text{ici}$ 时才是算力受限，等价于 $D/(2X) > C/W_\text{ici} \approx 2550 \Rightarrow X < D/(2*2550)$。如果 $D\approx 8k$，大概需要 $X<2$ 才行，这通常不成立——也就是说策略 2 基本总是通信受限。对策略 1 来说，当 $$B < C/W_\text{ici} = 2550$$ 时通信受限；这“经常但不总是”成立。

因此若 $B<2550$，两者都通信受限，且

$$T_\text{comms for Strategy 2} < T_\text{comms for Strategy 1} \Leftrightarrow \frac{4BF}{W_\text{ici}} < \frac{2DF}{W_\text{ici}}$$

也就是 $D>2B$（等价于 $2B<5100$）。这往往成立，因此在小 batch 时策略 2 有时更好。若 batch 很大（$B>2550$），我们比较

$$T_\text{comms for Strategy 2} < T_\text{math for Strategy 1} \Leftrightarrow \frac{4BF}{W_\text{ici}} < \frac{2BDF}{C}$$

它等价于 $2/W_\text{ici} < D/C$，也就是 $D>2*2550=5100$；对大模型通常成立。所以这条替代策略对大模型通常更好，除非 $D$ 很小。

*那为什么不总这么做？* 实践中有时确实会这么做，但让“一个输入的缩并维度被分片，而另一个输入却不分片到同一轴”并不常见。比如做 FSDP（见[第 5 部分](../training)），参数会沿 data 维分片，而激活也往往沿 data 维分片。因此这种不对齐的情况不太常出现。

{% enddetails %}

**问题 5（最小延迟）：** 我想在 TPU v4p 的 4x4x4 上，以尽可能低的延迟做一次 matmul：$A[I, J] \cdot_J B[J, K] \to C[I, K]$。假设输入可以任意分片，但输出必须在每个设备上都是复制的。输入应该怎么分片？总 FLOPs 与通信时间分别是多少？

{% details 点此查看（部分）答案 %}

这里不写完整答案，但先列出四个最可能的选项：

1. $A[I_{XYZ}, J] \cdot B[J, K]$，最后对结果做 AG
2. $A[I, J] \cdot B[J, K_{XYZ}]$，最后对结果做 AG
3. $A[I, J_{XYZ}] \cdot B[J_{XYZ}, K]$，最后对结果做 AR
4. $A[I, J] \cdot B[J, K]$（完全复制）

也可以考虑把不同逻辑维度分到不同网格轴上，但这通常不会改变最终代价。除 (4) 外，其余三种策略每颗 TPU 的 FLOPs 都相同，但通信不同。只要把每种的通信代价算出来，选最小的即可。结论（TL;DR）：(1) 与 (2) 一样好。

{% enddetails %}

**问题 6：** 在 TPU v5e 4x4 上做 $A[I_X, J_Y] \cdot_J B[J_Y, K] \to C[I_X, K]$，需要做哪些通信？通信 vs 计算分别耗时多少？

* 再问：$A[I_X, J] \cdot_J B[J_X, K_Y] \to C[I_X, K_Y]$ 呢？这是一种训练中的常见设置：组合 data、tensor 和 ZeRO 分片。
* 再问：$A[I_X, J] \cdot_J B[J, K_Y] \to C[I_X, K_Y]$ 呢？这是推理中常见设置：纯 tensor 并行（再加上 data）。

**问题 7：** 一个典型 Transformer block 有两张矩阵 $W_\text{in}[D, F]$ 与 $W_\text{out}[F, D]$（通常 $F \gg D$）。设 batch size 为 B，则该 block 计算为 $In[B, D] \cdot W_\text{in}[D, F] \cdot W_\text{out}[F, D]$。取 $D=8192$、$F=32768$、$B=128$，并假设都是 bfloat16。假设运行在 TPU v5e 2x2 slice 上，但我们假装每颗 TPU 只有 300MB 可用显存。为了在内存限制下尽量快，In、$W_\text{in}$、$W_\text{out}$、Out 应该怎么分片？通信与 FLOPs 各占多少？*提示：最终输出不必完全复制，但它应当与输入有相同的分片方式，以便这个“layer”能重复堆叠。*

{% details 点此查看（部分）答案 %}

先看内存：两张大矩阵每张都占 `2 * 8192 * 32768 = 536MB`。激活 `In` 大小是 `2 * 128 * 8192 = 2MB`（小到可以忽略）。每设备只有 300MB 余量，因此必须对 matmul 做分片。

1. $In[B_X, D] * W_\text{in}[D_{XY}, F] * W_\text{out}[F, D_{XY}] \rightarrow Out[B_X, D]$（常称 FSDP）
2. $In[B, D_{XY}] * W_\text{in}[D, F_{XY}] * W_\text{out}[F_{XY}, D] \rightarrow Out[B, D_{XY}]$（称 tensor parallelism）

第一种很糟，因为你需要先 AllGather 大权重或大激活。第二种需要开头一次 AllGather、结尾一次 ReduceScatter（比 AllReduce 便宜）。剩下的数学留作练习。

{% enddetails %}

**问题 8（挑战）：** 参考上面的代码片段，分配一个分片数组，用 pmap 或 shard_map 分别 benchmark 4 个主要通信原语（AllGather、AllReduce、ReduceScatter、AllToAll）。你可以用 `jax.lax.all_gather`、`jax.lax.psum`、`jax.lax.psum_scatter`、`jax.lax.all_to_all`。你理解这些函数的语义吗？它们各要多久？

**问题 9（分片 matmul 的另一种策略？）：** 上面在[案例 2](#case-2-one-multiplicand-has-a-sharded-contracting-dimension)我们说：当只有一个输入在缩并维度上分片时，应先 AllGather 被分片的矩阵，让缩并在本地完成。你可能会想到另一种策略：先做分片 matmul，然后再 AllReduce 结果（就像缩并维度两边都分片那样）。也就是 $A[I, J_X] *_J B[J, K] \to C[I, K]$ 可以按下面做：

1. $C[I, K] \\{ U_X \\} = A[I, J_X] \cdot B[J_X, K]$
2. $C[I, K] = \text{AllReduce}(C[I, K] \\{ U_X\\})$

请回答：

1. 对矩阵 $A[N, M]$ 与 $B[M, K]$，把这个算法用下标显式写出来，说明每个设备上具体做了什么计算。假设 $A$ 按 $A[I, J_X]$ 分片在 ND 个设备上，且最终输出要在所有设备上复制。
2. 如果你不要求最终结果在每个设备上复制，而允许它被分片（沿 N 或 K 维都行），上面的算法会如何变化？
3. 只看（2）的通信成本：它与“先 AllGather A 再做 matmul”的通信成本相比如何？

{% details 点此查看答案 %}

1. 先计算外积，结果存入 $$O[N, K]: o_{kj} = \sum_i a_{ki} b_{ij}$$。注意重复下标并不是缩并的那一维，因为这里我们在做外积。求和只在当前设备持有的 i 的范围上进行。比如缩并轴大小为 16，有 4 个设备：设备 0 的 i∈{0,1,2,3}；设备 1 的 i∈{4,5,6,7}；设备 2 的 i∈{8,9,10,11}；设备 3 的 i∈{12,13,14,15}。然后对每个设备上的 $O[N,K]$ 部分和做 AllReduce，得到完整 $O[N,K]$。
2. 第 2 步不必做 AllReduce，可以做更便宜的 ReduceScatter，并且可沿任一轴散射：$[N, K] \\{ U_X \\} \to [N_X, K]$ 或 $[N, K] \\{ U_X \\} \to [N, K_X]$。
3. 如正文所述：吞吐受限时，AllGather 的成本与 ReduceScatter 相同，等于你处理的完整矩阵大小。因此“先 gather 再 matmul”的通信量与 $NM$ 成正比（因为 AllGather 的是 $A$）；“先 matmul 再 reduce-scatter”的通信量与 $NK$ 成正比（因为散射的是 $O$）。因此两者通信成本之比是 `M/K`。

{% enddetails %}

**问题 10：AllToAll 的乐趣：** 上面的表里提到：在吞吐受限时，AllToAll 的时间比 AllGather/ReduceScatter 少一个 4 倍因子。本题会解释这个 4 从哪来，以及如果 ICI 只有单向链路（没有双向）这个因子会怎么变。

1. 先看单向链路。假设我们有 *D* 个设备组成 ring，要在 N x N 矩阵 $A[I_X, J]$ 上做 AllGather 或 ReduceScatter（为简单起见假设 $D$ 整除 $N$）。描述这两个 collective 需要做哪些通信，并计算整个算法过程中**穿过某一条 ICI 链路**的标量（float 或 int）总数。
2. 仍然是单向链路，考虑 AllToAll：它与 AllGather 的算法有什么不同？同样计算穿过某条 ICI 链路的标量总数。
3. 你会发现（1）与（2）的答案之比是个“很漂亮”的数。用直观语言解释这个因子来自哪里。
4. 现在引入双向通信：这会如何影响 AllGather 的总时间？
5. 双向通信会如何影响 AllToAll 的总时间？
6. 最后解释：在双向 ring 上，AllGather 与 AllToAll 的时间之比为什么是那个数？

{% details 点此查看答案 %}

（1）**解：** 每一步里，每个设备把矩阵的一个分片“条带”（大小 $$\frac{N}{D}\times N$$）发给最近邻。重复 $$D-1$$ 次，因为每个分片都要传给除起始设备之外的所有设备。因此每个设备总共发送 $$\frac{N^2(D-1)}{D}$$ 个标量，也就相当于这些标量流经某条 ICI 链路。

**答：** $$N^2 \left(1-\frac{1}{D}\right)$$，当 $$D\gg 1$$ 时近似 $$N^2$$。

（2）**解：** 从通信角度看，AllToAll 的关键区别是：一个设备上的 shard 不必被发给所有其他设备。比如 4 个设备的 ring，设设备 0 的 shard 是 $$[A,B,C,D]$$（这里 A/B/C/D 都是矩阵块）。A 不需要传；B 要去设备 1；C 去设备 2；D 去设备 3。所以第一步把 B/C/D 发送到设备 1；第二步设备 1 再把 C/D 往设备 2 传；第三步设备 2 只把 D 往设备 3 传。总传输量是 $$(\text{A/B/C/D 的大小})\times(3+2+1)$$。一般情况下，A/B/C/D 的大小是 $$\frac{N^2}{D^2}$$，而 $3+2+1$ 推广到 D 设备后变为 $$((D-1)+(D-2)+\ldots+1)=\frac{D(D-1)}{2}$$。因此单条 ICI 链路上的总标量数是 $$\frac{N^2(D-1)}{D\times 2}$$。

**答：** $$\frac{N^2}{2}\left(1-\frac{1}{D}\right)$$，当 $$D\gg 1$$ 时近似 $$\frac{N^2}{2}$$。

（3）**解：** 因子就是 $$\frac{1}{2}$$：在单向 ring 上，AllToAll 的成本大约是 AllGather/ReduceScatter 的一半。根源在于：AllGather 每一步都传同样大小的块，共传 $D-1$ 次，也就是 $$\text{小块大小}\times(D+D+\ldots+D)$$；而 AllToAll 传的是递减序列 $$\text{小块大小}\times(D + D-1 + D-2 + \ldots + 1)$$。而 $$1+2+\ldots+n = n(n+1)/2$$ 正是“多出一个 2”的来源。

（4）**解：** 在双向 ring 上，每条“条带”可以同时向两侧发送，因此单条链路需要承载的标量数减少一半。

（5）**解：** 这里相比单向会赢 4 倍。可以看设备 0 上那条条带里每个大小为 $(N^2/D^2)$ 的块的命运：单向时，你要把其中一个块传 $D-1$ 距离、另一个传 $D-2$，直到 1；双向时你把条带拆成左右两份，最大只需要传到 $\lfloor D/2\rfloor$。对应的求和变成 $$D/2 + D/2-1 + D/2-2 + \ldots = (D/2)\cdot(D/2+1)/2$$，当 $$D$$ 很大时约为 $$D^2/8$$。而单向时是 $$D^2/2$$，因此赢了 4 倍。

（6）**解：** 单向 ring 上，我们已经看到 AllToAll 比 AllGather 快 2 倍，因为不需要把完整条带发到每个设备；再加上双向后，AllToAll 再赢 4 倍，而 AllGather 只赢 2 倍。把这些比值合起来，就得到最终的 4 倍因子。

{% enddetails %}

<h3 markdown=1 class="next-section">第 3 部分就到这里！第 4 部分会讲 Transformer 的数学推导，[点这里](../transformers)！</h3>
