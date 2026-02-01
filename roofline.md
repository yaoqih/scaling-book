---
layout: distill
title: "屋顶线（Roofline）全解"
# permalink: /main/
description: "把算法跑在硬件上时，通常会被三件事卡住：算得有多快（OPs/秒）、数据搬得有多快（字节/秒），以及能存下多少数据（字节）。屋顶线（roofline）约束让我们可以对一次计算的耗时做上界与下界估计。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 1

previous_section_url: ".."
previous_section_name: "第 0 部分：导言"

next_section_url: ../tpus
next_section_name: "第 2 部分：TPU"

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

  - name: 时间都去哪儿了？
  - subsections:
    - name: "可视化屋顶线"
    - name: "矩阵乘法"
    - name: "网络通信屋顶线"
  - name: 练习题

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

## 时间都去哪儿了？

先从一个看似“幼稚”的问题开始：*为什么某个算法要跑 50ms，而不是 50s 或 5ms*？模型里到底发生了什么在吃时间？我们应该期望它大概跑多久？

**计算：**深度学习模型本质上就是一堆矩阵乘法；每个矩阵乘法由浮点乘法与加法等“运算”（FLOPs）组成。加速器的算力决定了它们要算多久：

$$\begin{equation}
T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}}
\end{equation}$$

比如，NVIDIA H100 的 bfloat16 峰值大约是 9.89e14 FLOPs/s<d-footnote>bf16 是 <a href="https://en.wikipedia.org/wiki/Bfloat16_floating-point_format">bfloat16</a> 的缩写，一种 ML 里很常见的 16 位浮点格式。</d-footnote>，而 TPU v6e 的峰值大约是 9.1e14 FLOPs/s。<d-footnote>H100 和 B200 通常只能达到标称峰值 FLOPs 的 80–85%，而 TPU 在正常使用中更接近 95%。</d-footnote>因此，做 1e12 次 FLOPs，在 H100 上大约需要 `1e12 / 9.89e14 = 1.01ms`；在 TPU v6e 上大约需要 `1e12 / 9.1e14 = 1.1ms`。<d-footnote>注意这些芯片的定价不同，这里并没有按成本做归一化比较。</d-footnote>

**芯片内通信：**在一颗加速器内部，张量需要在片上存储（HBM）与计算核心之间来回搬运。这个链路的带宽通常叫作 “HBM 带宽”<d-footnote>NVIDIA 也会把它叫作 “memory bandwidth（内存带宽）”。</d-footnote>。在 H100 上，[大约是 3.35TB/s](https://www.nvidia.com/en-us/data-center/h100/)；在 TPU v6e 上，[大约是 1.6TB/s](https://cloud.google.com/tpu/docs/v6e)。

**芯片间通信：**当我们把模型分布到多颗加速器上时，张量经常需要在它们之间传输。硬件上通常会有几种不同的通信通道（如 ICI、DCN、PCIe），它们的带宽各不相同。

无论是芯片内还是芯片间，通信都用“字节/秒”来衡量；总通信时间可以用下面这个式子估计：

$$\begin{equation}
T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Network/Memory Bandwidth Bytes/s}}
\end{equation}$$

通常（但并非总是），单芯片内的计算可以与芯片内/芯片间通信重叠。这意味着：**训练与推理时间可以用计算时间与通信时间的较大者作为下界**；也可以**用两者之和作为上界**。在实践中，我们常以“最大值”为优化目标：代数更简单，而且通过尽量让通信与计算重叠，我们往往能逼近这个界限。若以最大值为目标，上界与下界最多只差 2 倍，因为 $T_\text{math} + T_\text{comms} \leq 2 * \max(T_\text{math}, T_\text{comms})$。要进一步提高精度，就需要对“重叠区”与各种额外开销建模；这通常要结合你具体的模型与目标系统做 profiling 才能校准。

$$\begin{equation}
T_\text{lower}=\max(T_\text{math}, T_\text{comms})
\end{equation}$$

$$\begin{equation}
T_\text{upper} = T_\text{math} + T_\text{comms}
\end{equation}$$

如果我们假设通信与计算可以完美重叠，那么当 $T_\text{math} > T_\text{comms}$ 时，硬件就能被充分利用——我们称之为“算力受限（compute-bound）”。当 $T_\text{comms} > T_\text{math}$ 时，我们就会变成“通信受限（communication-bound）”：加速器会有一部分 FLOPs/s 浪费在等数据搬运上。判断某个算子更偏算力受限还是通信受限，一个常用指标是它的“**算术强度（arithmetic intensity）**”，也常叫“**操作强度（operational intensity）**”。

**定义：**算法的算术强度，等于它执行的总 FLOPs 除以需要通信（芯片内或芯片间）的总字节数。

$$\begin{equation}
\text{Arithmetic Intensity} = \frac{\text{Computation FLOPs}}{\text{Communication Bytes}}
\end{equation}$$

算术强度衡量的是某个算子“每搬 1 字节能做多少 FLOPs”。一阶近似下，当算术强度很高时，$T_\text{math}$ 相对 $T_\text{comms}$ 更大，我们通常能吃满大部分可用 FLOPs；反过来则通信更慢、算力被闲置。两者交叉的拐点，就是硬件的“峰值算术强度（peak arithmetic intensity）”：峰值 FLOPs/s 与带宽之比。

$$\begin{align*}
T_\text{math} > T_\text{comms} \Leftrightarrow \frac{\text{Computation FLOPs}} {\text{Accelerator FLOPs/s}} > \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} & \\[0.5em]
\Leftrightarrow \frac{\text{Computation FLOPs}}{\text{Communication Bytes}} > \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}} & \\[0.5em]
\Leftrightarrow \text{Intensity}(\text{Computation}) > \text{Intensity}(\text{Accelerator}) & \\
\end{align*}$$

$\text{Intensity}(\text{Accelerator})$ 表示：当我们的加速器达到峰值 FLOPs/s 时所需的算术强度。**以 TPU v5e 的 MXU 为例，这个值大约是 240 FLOPs/字节**：因为 TPU 的峰值是 `1.97e14` FLOPs/s，而从 HBM 读取的带宽约为 `8.2e11` 字节/s。<d-footnote>MXU 是 TPU 上的矩阵乘单元。这里特意说明，是因为 TPU 还有其他加速器（如 VPU）负责逐元素运算，它们的峰值 FLOPs/s 不同。</d-footnote>这意味着：如果某个算法的算术强度低于 240 FLOPs/字节，它就会被“搬字节”卡住，从而无法充分利用硬件。<d-footnote>这只在算法从 HBM 读取权重、并且在 MXU 上运行时成立。正如下一节会提到的，有时我们可以把参数放在带宽更高的 VMEM 中。很多算法也会跑在 VPU 上，性能特性不同。</d-footnote>我们来看一个例子：

**<span style="color:#7ab5ff">例子（点积）</span>：**要用 bfloat16 精度计算两个向量的点积 `x • y: bf16[N], bf16[N] → bf16[1]`，我们需要从内存中加载 $x$ 和 $y$（每个都是 $2 * N = 2N$ 字节），做 $N$ 次乘法与 $N-1$ 次加法，并把结果的 $2$ 字节写回 HBM：
$$\begin{equation}
\text{Intensity}(\text{dot product}) = \frac{\text{Total FLOPs}}{\text{Total Bytes}} = \frac{N + N - 1}{2N + 2N + 2} = \frac{2N - 1}{4N + 2} \rightarrow \frac{1}{2}
\end{equation}$$

当 $N\rightarrow\infty$ 时，上式趋近 $\frac{1}{2}$。也就是说，点积的算术强度大约是 $\frac{1}{2}$：每加载 1 字节，只能做 0.5 次浮点运算。这显然低于硬件的峰值算术强度，所以我们会是通信/带宽受限。<d-footnote>严格来说，上面的 240 并不是这里该对比的数：正如下一节会看到的，点积跑在 VPU 而不是 MXU 上。TPU v5p 的 VPU 峰值大约是 7e12 FLOPs/s，因此它的临界算术强度大约是 3；这里我们仍然有点偏通信受限。无论如何，算术强度低且几乎不随规模增长，意味着在大多数硬件上都很难做到算力受限。</d-footnote>

### 可视化屋顶线

我们可以用 **屋顶线图（roofline plot）**把“算力”和“带宽”的权衡画出来：纵轴是算法在某硬件上可达到的峰值吞吐（FLOPs/s），横轴是算法的算术强度。下面是一个双对数示例图：

{% include figure.liquid path="assets/img/roofline-improved.png" class="img-fluid" caption="<b>图：</b>一个屋顶线图示例：两种算术强度不同的算法（Algo 1、Algo 2），以及它们在不同带宽（BW1、BW2）下对应的理论峰值吞吐。红色区域表示：在两种带宽下都受带宽限制，会浪费一部分硬件峰值 FLOPs/s；黄色区域表示：只在较低带宽（BW1）下受限；绿色区域表示：在所有带宽下都算力受限。在这里，我们已经用满加速器峰值 FLOPs/s，继续提升带宽或算术强度都不会再带来收益。" %}

如图所示，随着算术强度变大（从左到右），算法的吞吐（FLOPs/s）一开始会近似线性增长，直到撞上硬件的临界算术强度——以 TPU v5e 为例是 240。算术强度低于这个阈值的算法，会受带宽限制（红色区域）；右侧的算法则能吃满算力（绿色区域）。图里 Algo 1 偏通信/带宽受限，只用到了硬件峰值 FLOPs/s 的一部分；Algo 2 则是算力受限。一般来说，要提升算法性能，要么提高它的算术强度，要么提高可用内存带宽（比如从 BW1 升到 BW2）。

### 矩阵乘法

来看我们很快就会最爱的算法：矩阵乘法（matmul）。记 $X * Y \rightarrow Z$，其中 $X$ 的形状为 $\text{bf16}[B, D]$，$Y$ 的形状为 $\text{bf16}[D, F]$，$Z$ 的形状为 $\text{bf16}[B, F]$。做一次 matmul，需要加载 $2DF + 2BD$ 字节，执行 $2BDF$ FLOPs，并把 $2BF$ 字节写回。<d-footnote>严格来说是 $BF \times (2D - 1)$ FLOPs，但近似 $2BDF$ 已够用。来源是 $BDF$ 次乘法与 $BF * (D-1)$ 次加法。更多细节见第 4 节。</d-footnote><d-footnote>matmul 的输出严格说是 float32，但通常在写回 HBM 前会 cast 回 bfloat16。</d-footnote>因此：

$$\begin{equation}
\text{Intensity}(\text{matmul}) = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF}
\end{equation}$$

如果我们假设“batch size” $B$ 相对 $D$ 和 $F$ 很小，就能得到一个很漂亮的简化：

$$\begin{equation}
\frac{BDF}{BD + DF + BF} \approx \frac{BDF}{DF} = B
\end{equation}$$

$$\begin{equation}
\text{Intensity}(\text{matmul}) > \text{Intensity}(\text{TPU}) \implies B > \frac{1.97e14}{8.20e11} = 240
\end{equation}$$

这个假设对 Transformer 的 matmul 很常见：我们通常每个副本（per-replica）的本地 batch 规模是 $B < 1024$ 个 token（*不是序列数*），但 $D$ 和 $F$ 往往都大于 8000。因此，一个非常简单的经验法则是：当每个副本<d-footnote>这里强调 per-replica：如果我们通过模型分片让 matmul 用上更多芯片，算力与内存带宽通常会同时按比例增加，因此“临界 batch size”对模型权重的每一份独立拷贝成立。</d-footnote>的 token batch 大于 240 时，就会进入算力受限（compute-bound）。

<p markdown=1 class="takeaway">**要点：**在大多数 TPU 上，要让一个 bfloat16 的 matmul 处于算力受限，需要每个副本的 token batch 大于 240。<d-footnote>注意这 _不是_ 通常意义上的“序列 batch size”。很多屋顶线只取决于 token 数量——不管这些 token 属于同一个序列还是不同序列。比如：在 128 张 GPU 上跑 512 条序列、每条 4096 token 的 batch，总 token 数是 `512 * 4096 = 2M`，那么每张卡的本地 token batch 大约是 16k。</d-footnote></p>

当然，这条规则也有一些重要的例外，我们会在后面的题目里进一步展开，尤其是量化相关（例如：激活做了量化，但 FLOPs 仍按高精度算）。不过它依然是个值得记住的经验：对 GPU 来说，这个数通常略高一些（更接近 300），但结论相同。并且，当我们把一个大 matmul [分解成许多小 matmul](https://docs.jax.dev/en/latest/pallas/tpu/matmul.html#your-first-matrix-multiplication-kernel) 时，tile 大小也会影响强度。<d-footnote>做大矩阵乘时，我们需要把它切成能放进更高带宽片上存储（VMEM/SMEM/TMEM）的 tile。这样会导致某些块被重复加载，因此“只加载 $O(N^2)$ 字节”就不再严格成立。以一个 $(m, k) \cdot (k, n)$ matmul 为例，tile 大小是 $bm$, $bk$, $bn$。令 $tm = m / bm$ 等，则总 FLOPs 为 $2 \cdot tm \cdot tn \cdot tk \cdot bm \cdot bn \cdot bk$，总字节数为 $2 \cdot tm \cdot tn \cdot (tk \cdot (bm \cdot bk + bk \cdot bn) + 2 \cdot bm \cdot bn)$。忽略最后一项时，强度近似为 $bm \cdot bn / (bm + bn)$，和上面的结论相呼应。</d-footnote>更底层的 GPU/TPU 细节我们会在[下一节](../tpus)展开。

### 网络通信屋顶线

到目前为止，我们讨论的都是“内存带宽屋顶线”，而且都发生在**单颗芯片内部**。但这绝不是唯一情况。事实上，本书里我们真正关心的很多屋顶线，都会涉及**芯片间通信**：尤其是那些矩阵被切分到多块 TPU 上的矩阵乘法。

举个稍微“刻意”的例子：我们要相乘两个大矩阵 $X\sim \text{bfloat16[B, D]}$ 与 $Y \sim \text{bfloat16[D, F]}$，并且它们沿着 $D$ 维均匀切到 2 块 TPU/GPU 上。要完成这次乘法（正如[第 3 节](../sharding)会讲到的），我们可以让每块芯片各算一半：TPU 0 计算 `A = X[:, :D // 2] @ Y[:D // 2, :]`，TPU 1 计算 `B = X[:, D // 2:] @ Y[D // 2:, :]`；然后把得到的“部分和（partial sums）”互相拷过去并相加。假设每个方向能拷 `4.5e10` 字节/秒，每块芯片的算力是 `1.97e14` FLOPs/s，那么 $T_\text{math}$ 和 $T_\text{comms}$ 分别是多少？

$T_\text{math}$ 显然是之前的一半：因为每块芯片只做了一半的工作。<d-footnote>这里我们忽略了把两份部分和相加所需的 FLOPs（额外的 BF 次加法），但这通常可以忽略。</d-footnote>

$$T_\text{math} = \frac{2BDF}{2 \cdot \text{Accelerator FLOPs/s}} = \frac{BDF}{1.97e14}$$

那 $T_\text{comms}$ 呢？此时它指的是**芯片间通信**时间：发送的总字节数除以网络带宽，即：

$$T_\text{comms} = \frac{2BF}{\text{Network Bandwidth}} = \frac{2BF}{4.5e10}$$

因此，我们会在什么条件下变成“算力受限”（这次是**相对于芯片间网络**而言）？当 $$\text{Intensity}(\text{matmul (2-chips)}) > \text{Intensity}(\text{TPU w.r.t. inter-chip network})$$ 时就会发生。等价地，当 $\frac{BDF}{2BF} = \frac{D}{2} > \frac{1.97e14}{4.5e10} = 4377$，也就是 $D > 8755$ 时成立。注意：和之前不同，这个临界阈值现在依赖 $D$ 而不是 $B$！不妨想想原因是什么。这个例子只是冰山一角，但它说明：这种“跨芯片通信屋顶线”对于判断我们何时能把算子并行到多块 TPU 上至关重要。

## 练习题

**问题 1（int8 matmul）：**假设我们想用 int8 精度（每个参数 1 字节）来做矩阵乘 $X[B, D] \cdot_D Y[D, F] \rightarrow Z[B, F]$，而不是 bfloat16（每个参数 2 字节），<d-footnote>这里以及后文我们用 $A \cdot_D B$ 表示乘法沿 $D$ 维做 contraction（张量收缩）。这算是一种“借用” einsum 记号的写法。</d-footnote>因为 TPU/GPU 往往能在更低精度下跑得更快。

1. 需要从内存加载多少字节？需要写回多少字节？
2. 总共做了多少 OPs？
3. 算术强度是多少？
4. 用屋顶线估计 $T_\text{math}$ 和 $T_\text{comms}$ 分别是多少？整个操作的合理上下界是什么？

假设 HBM 带宽是 `8.1e11` 字节/s，int8 的峰值 OPs/s 是 `3.94e14`（大约是 bfloat16 的 2 倍）。

{% details 点此查看答案 %}

1. 因为参数存成 int8，每个参数 1 字节，所以从 HBM 读取 $$BD + DF$$ 字节，写回 $$BF$$ 字节。
2. 总 OPs 和 bfloat16 情况相同；只是理论上 int8 的 OPs/s 更高。所以 FLOPs 仍是 $2BDF$。
3. 算术强度为 $$2BDF / (BD + DF + BF)$$。若同样假设 $$B \ll D$$ 且 $$B \ll F$$，可近似为 $$2B$$，也就是说判据变成 $B > \text{HBM 的 int8 峰值算术强度} / 2$。代入给定数字，int8 的峰值算术强度为 `3.94e14 / 8.1e11 = 486`，因此 $B > 486 / 2 = 243$。你会发现几乎没变！
4. $$T_\text{math} = 2BDF / 3.94e14$$，$$T_\text{comms} = (BD + DF + BF) / 8.1e11$$。因此合理下界是 $$\max(T_\text{math}, T_\text{comms})$$，上界是 $$T_\text{math} + T_\text{comms}$$。

{% enddetails %}

**问题 2（int8 权重 + bf16 激活）：**实践中，权重和激活往往会用不同的量化策略：我们可能把权重存得很低精度，但激活（以及计算）保留较高精度。假设我们把权重量化为 int8，但激活（以及计算）仍用 bfloat16。batch size 多大时会变成算力受限？假设 bfloat16 峰值为 `1.97e14` FLOPs/s。

*提示：这对应 `bfloat16[B, D] * int8[D, F] -> bfloat16[B, F]`，其中 $B$ 就是“batch size”。*

{% details 点此查看答案 %}

同样假设 B 很小，我们仍然需要做 2BDF 次 bfloat16 FLOPs，但权重只有 DF（而 bfloat16 权重会是 2DF）。这意味着当 $$2B > 240$$，也就是 $$B > 120$$ 时就会进入算力受限。门槛大幅降低：如果我们能把权重量化到 int8（这通常比较容易），但计算仍按 bfloat16 跑，就能获得一个相当实在的效率提升（当然，如果连 OPs 都能按 int8 跑会更好）。

{% enddetails %}

**问题 3：**沿用问题 2 的设定，分别在 $F = D = 4096$ 与 $F = D = 1024$ 两种情况下，画出“峰值 FLOPs/s 随 $B$ 变化”的屋顶线图。*请使用精确的加载字节数，而不是近似。*

{% details 点此查看答案 %}

对应的图如下：

{% include figure.liquid path="assets/img/roofline-plot-q3.png" class="img-fluid img-small" %}

注意：两种设置最终都能达到硬件峰值 FLOPs/s，但更大的 D/F 会更早“吃满”。当 D=F=1024 时，临界 batch size 几乎翻倍。生成这张图的代码如下：

```py
import matplotlib.pyplot as plt
import numpy as np

bs = np.arange(1, 512)

def roofline(B, D, F):
  total_flops = 2*B*D*F
  flops_time = total_flops / 1.97e14
  comms_time = (2*B*D + D*F + 2*B*F) / 8.2e11
  total_time = np.maximum(flops_time, comms_time)
  return total_flops / total_time

roofline_big = roofline(bs, 4096, 4096)
roofline_small = roofline(bs, 1024, 1024)

plt.figure(figsize=(8, 4))
plt.plot(bs, roofline_big, label='F=D=4096')
plt.plot(bs, roofline_small, label='F=D=1024')
plt.legend()
plt.xlabel('batch size')
plt.ylabel('peak bfloat16 FLOPs/s on TPU v5e')
plt.grid()
```

{% enddetails %}

**问题 4：**如果我们想做 $\text{int8[B, D]} *_D \text{int8[B, D, F]} \rightarrow \text{int8[B, F]}$，也就是设想每个 batch 元素都有一张不同的矩阵，那么这个操作的算术强度是多少？

{% details 点此查看答案 %}

先分别算总 FLOPs 与总通信字节数。

1. 总 FLOPs：本质上不变，因为我们还是在做同样数量的 $$BD \times DF$$ matmul（第 4 节会更详细讨论），所以仍然是 $$2BDF$$。
2. 总通信：这次大得多：$$BD + BDF + BF$$。
3. 因此算术强度为 $$2BDF / (BD + BDF + BF)$$。由于分母里 $$BDF$$ 占主导，近似为 $$2$$。也就是说它几乎不随 batch size 变化，而是近似常数。这很糟糕：意味着不管怎么调，你基本都会是通信受限。

{% enddetails %}

**问题 5（GPU 的内存屋顶线）：**使用 NVIDIA 给出的 [H100 SXM 规格表](https://www.nvidia.com/en-us/data-center/h100/)，计算在 H100 上 bfloat16 的矩阵乘要到多大的 batch size 才会进入算力受限。*注意：Tensor Core 的 FLOPs 数字带了“结构化稀疏（structured sparsity）”前提，因此标称值是实际可达（不带稀疏）的两倍。*

{% details 点此查看答案 %}

从规格表可见，bfloat16 的标称 FLOPs 是 `1.979e15` FLOPs/s，并带有 “with sparsity” 的注释。去掉稀疏后，真实可达值约为它的一半，也就是接近 `1e15` FLOPs/s。内存带宽为 3.35TB/s，即 `3.35e12` 字节/s。因此临界 $B_\text{crit}$ 约为 `1e15 / 3.35e12 = 298`，和 TPU 的结果很接近。

{% enddetails %}

<h3 markdown=1 class="next-section">第一部分就到这里！第二部分我们会看真实 TPU 如何处理 FLOPs 与通信，[点这里进入](../tpus)。</h3>
