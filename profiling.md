---
layout: distill
title: "如何给 TPU 程序做性能分析"
# permalink: /main/
description: "到目前为止，我们基本都在做“纸上谈兵”：基于硬件屋顶线做手算估计。它能帮你走很远，但很多优化最终还是要落到工程细节：XLA 编译器到底怎么工作？当它没把事干好时，如何用 JAX/TensorBoard Profiler 之类工具定位问题？本章就讲这些。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 9

previous_section_url: "../applied-inference"
previous_section_name: "第 8 部分：部署 LLaMA"

next_section_url: ../jax-stuff
next_section_name: "第 10 部分：JAX 全解析"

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
  - name: "鸟瞰 TPU 软件栈"
  - name: "JAX Profiler：多用途 TPU 性能分析器"
  - subsections:
    - name: "Trace Viewer（时间线）"
    - name: "如何读懂一个 XLA op"
    - name: "Graph Viewer（图视图）"
    - name: "看一个“近似真实”的 profile"
    - name: "Memory Profile（内存）"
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

## 鸟瞰 TPU 软件栈

Google 提供了多层次的 TPU 编程接口：从高层的 JAX，到更底层的 Pallas，甚至直接写 HLO。大多数开发者只写 JAX：用类 NumPy 的线性代数写法描述计算，然后交给编译器自动把它编译成在 TPU 上高效运行的代码。

下面是一个简单例子：用 JAX 把两张矩阵乘起来：

```py
import jax
import jax.numpy as jnp

def multiply(x, y):
  return jnp.einsum('bf,fd->db', x, y)

y = jax.jit(multiply)(jnp.ones((128, 256)), jnp.ones((256, 16), dtype=jnp.bfloat16))
```

调用 `jax.jit` 后，JAX 会 trace 这个函数，并生成一个更低层的 IR： [StableHLO](https://openxla.org/stablehlo)（一个平台无关的 ML 计算 IR）；随后 XLA 编译器再把它 lower 成 HLO。编译器会跑很多 pass 来决定 fusion、layout 等，最终形成你在 JAX profile 里能看到的 HLO。HLO 以一种类似 LLVM 图的方式表达 JAX 代码里的核心线性代数操作（matmul、逐元素算子、卷积等）。例如，下面就是上面程序对应的一个精简版 HLO<d-footnote>想拿到这个 HLO，你可以运行 `jax.jit(f).lower(*args, **kwargs).compile().as_text()`。</d-footnote>：

```c
ENTRY %main.5 (Arg_0.1: f32[128,256], Arg_1.2: bf16[256,16]) -> f32[16,128] {
  %Arg_1.2 = bf16[256,16]{1,0} parameter(1), metadata={op_name="y"}
  %convert.3 = f32[256,16]{1,0} convert(bf16[256,16]{1,0} %Arg_1.2),
  %Arg_0.1 = f32[128,256]{1,0} parameter(0), metadata={op_name="x"}
  ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1},
}
```

HLO 的语法我们马上就讲；先注意一点：它和上面的 JAX 代码其实对应得很清楚。比如：

```c
ROOT %dot.4 = f32[16,128]{1,0} dot(f32[256,16]{1,0} %convert.3, f32[128,256]{1,0} %Arg_0.1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
```

这就是上面真正执行的 matmul：把两张 f32 矩阵分别沿着第 0/1 个维度做 contraction。

**要把 HLO 变成能在 TPU 上执行的代码，XLA 会先把它 lower 成 LLO（low-level optimizer）IR。**LLO 更贴近硬件：它会直接“编排” TPU 的动作，比如安排不同内存之间的拷贝、把数组送进脉动阵列（systolic array）计算等。LLO 里包含把 buffer 推入脉动阵列、把结果取出、以及调度 DMA 在 TPU 的不同内存空间间搬运数据等原语。lower 到 LLO 后，才会进一步编译成机器码，加载进 TPU 的 IMEM 并执行。

当程序跑得不够快时，我们主要还是在 JAX 这一层做优化。但很多时候，你必须理解一些 HLO 的语义，才能知道代码在 TPU 上到底怎么跑的。更底层出了问题时，我们还会再拉一个“逃生舱门”：用 [Pallas](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html) 写自定义 kernel。要查看程序的 HLO 以及运行时统计信息，我们会用 JAX profiler。

## JAX Profiler：多用途 TPU 性能分析器

JAX 提供了一个“多用途”的 TPU profiler，包含不少工具，帮助你理解程序在 TPU 上运行时到底发生了什么。你可以用 `jax.profiler` 模块在程序运行时抓 trace，记录每个子组件耗时、对应的 HLO、内存使用情况等。比如下面代码会把 trace 输出到 `/tmp/tensorboard`，然后你就能在 TensorBoard 里查看（[这里](https://docs.jax.dev/en/latest/profiling.html#tensorboard-profiling)有一步步教程）。

```python
import jax
with jax.profiler.trace("/tmp/tensorboard"):
  key = jax.random.key(0)
  x = jax.random.normal(key, (1024, 1024))
  y = x @ x
  y.block_until_ready()

# Now you can load TensorBoard in a Google Colab with
#
# !pip install tensorboard tensorboard-plugin-profile
# %load_ext tensorboard
# %tensorboard --logdir=/tmp/tensorboard
#
# or externally with
#
# > tensorboard --logdir=/tmp/tensorboard
#
```

下面是 profiler 能做什么的一个总览：

{% include figure.liquid path="assets/img/xprof-overview.png" class="img-fluid" %}

进入 TensorBoard 之后，profiler 里有几个关键 tab，能帮你读懂程序：

1. **Trace Viewer**：展示 TPU 上实际发生的事情的详细时间线。
2. **Graph Viewer**：展示 HLO 计算图，帮助你看清各部分如何连接、以及数组如何分片。
3. **Memory Profile / Memory Viewer**：展示程序的内存使用情况。

profile 不太好“打包分享”，但[这里](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)有个 Perfetto 链接，至少能看到一个简单 Transformer 的 Trace Viewer 部分。[这个 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)可以生成完整的 JAX/TensorBoard trace，供你自己折腾。

### Trace Viewer（时间线）

**Trace Viewer 可能是整个 profiler 里最有用的部分。**下面例子展示了一个简单 Transformer，并标注了各个组件；名称来自代码中提供的 label。

{% include figure.liquid path="assets/img/trace-viewer.png" class="img-fluid" %}

Trace Viewer 按时间顺序展示每个 TPU core 上发生的所有动作。这里我们只看 TPU:0，因为通常所有 TPU 执行的指令是一致的。几个关键点：

1. 最上面一行（XLA Ops）是实际在 TPU 上跑的操作（名字就是 HLO 名称）。其他行多是基于 `jax.named_scope`、`jax.named_call` 和 Python 栈信息推出来的近似 trace。
2. 观察重复出现的块，我们可以在这里定位出单层结构；结合代码/Transformer 工作方式，也能看出哪些是 attention、哪些是 MLP。
3. 点击某个 XLA op，可以看到它在代码里对应的位置（这对理解 trace 很有用），并能跳转到 Graph Viewer。

<p markdown=1 class="takeaway">**小技巧：**Trace Viewer 可以用“打游戏式”键位导航：A/D 左右平移，W/S 放大缩小；熟练后会顺手很多。</p>

### 如何读懂一个 XLA op

HLO 其实没那么难读，而且它能非常直接地告诉你：trace 里某一段到底对应什么计算。下面是一个叫 fusion.3 的 op：

```py
%fusion.3 = bf16[32,32,4096]{2,1,0:T(8,128)(2,1)S(1)} fusion(bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32), kind=kCustom, calls=%all-reduce-scatter.3
```

我们把它拆开看：

* **Op 名称**：fusion.3
  * dot 或 fusion op 通常是一组操作：最多包含 1 次矩阵乘法，外加一些相关的逐元素 VPU 算子。
* **形状（shape）**：`bf16[32,32,4096]`
  * 这是该 op 输出张量的形状。dtype 是 bf16（每个元素 2 字节），shape 是 `[32,32,4096]`。
* **布局（layout）**：`{2,1,0:T(8,128)(2,1)}`
  * 它描述了各轴在物理内存中的顺序（类似列主/行主），以及 padding/tiling 信息。下面会展开。
* **内存位置**：S(1)
  * S(1) 表示这个数组在 VMEM 中；S(0)（有时省略）是 HBM；S(2)、S(3) 是其他内存空间。
* **输入参数**：`bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)} %fusion.32`
  * 这个 op 有一个输入：名为 fusion.32 的 bf16 数组，带着对应 shape/layout；也就说明了它由谁喂给谁。

我们再用一个更简单的例子来理解这套记号：

`f32[3,5]{1,0:T(2,2)}`

它表示：该 op 返回一个 shape 为 `[3, 5]` 的 float32 数组，并带有 tiling `{1,0:T(2,2)}`。tiling 虽然不是每次都必须深究，但简单说，它描述了一个 N 维数组在内存里如何“连续铺开”。下面是它的示意图：

{% include figure.liquid path="assets/img/tiling.png" class="img-fluid" %}

在 `{1,0:T(2,2)}` 里，`1,0` 这一段表示各维在物理内存里的顺序（从最 minor 到最 major）。你可以从右往左读，再对照 `f32[3,5]` 的各维，就能推断出数组的物理布局。在这个例子里，物理布局就是 `[3,5]`，和逻辑 shape 一致。
接下来 `T(2,2)` 表示：数组按 `(2, 2)` 分块（tile）。在每个 tile 内，数组先按行（**row-major**），再按列排布；也就是 `(0, 0)` 后面是 `(0, 1)`，再到 `(1, 0)`、`(1, 1)`。因为 `T(2, 2)` 的缘故，数组会被 padding 到 `[4, 6]`，内存占用膨胀约 1.6 倍。对上面那个 bf16 大数组 `bf16[32,32,8192]{2,1,0:T(8,128)(2,1)S(1)}`，`T(8,128)(2,1)` 说明它有两层 tiling：外层 `(8, 128)`，内层 `(2, 1)`（bf16 常用这个内层 tiling，确保加载总是 4 字节对齐/倍数）。例如，下面是 `bf16[4,8]{1,0:T(2,4)(2,1)}`（颜色表示 (2,4) tile，红框表示 (2,1) tile）：

{% include figure.liquid path="assets/img/tiling2.png" class="img-fluid img-small" %}

tiling 会影响张量块加载到 VMEM 的效率；XLA 有时会在程序内部插入 copy 来“重铺砖（retile）”或“重排布局（re-layout）”，而这可能带来不小的开销。<d-footnote>JAX 提供了一个实验性特性来规避这个问题：允许 XLA 计算输入的“偏好 layout”。当你用 `jax.jit` 做 JIT 编译时，通常会传入一些“mock”输入来告诉 JAX shape/dtype；这些输入往往也携带 tiling 信息，但未必最优。你可以把输入 layout 指定为 AUTO，`jax.jit` 会返回 jitted 程序偏好的 layout；随后你可以显式按这个 layout 载入张量，避免程序内部额外 copy。</d-footnote>

### Graph Viewer（图视图）

上面的某些 fusion 看起来可能很复杂，但 XLA Graph Viewer 会让它们更容易读。比如这是一个相当复杂的 fusion 的图视图：

{% include figure.liquid path="assets/img/graph-viewer.png" class="img-fluid" %}

多看一些 HLO 图、并尝试把 HLO op 对应回你在 profile 的代码，这件事非常有帮助。鼠标悬停在某个框上，常常能看到函数定义所在的代码行。

### 看一个“近似真实”的 profile

[这个 Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)里有一个“假的 Transformer”的示例 profile。如果你赶时间，也可以直接打开 [Perfetto 链接](https://ui.perfetto.dev/#!/?s=fa9f13b487bde622707c1a503f9227c34594760a)，至少能看 Trace Viewer。我特意用了很多 `jax.named_scope` 来标注 trace，方便你定位各部分在干什么。

{% include figure.liquid path="assets/img/transformer-xprof.png" class="img-fluid" %}

先看一眼 profile，尽量搞清楚每一段在做什么。我们从 FFW 块开始拆解：

{% include figure.liquid path="assets/img/transformer-ffw.png" class="img-fluid" %}

这里我们放大到了 FFW 块。你会看到 up-projection 这个 op 是一个 fusion（matmul）：输入是 `bf16[8, 1024, 8192]` 和 `bf16[8192, 16384]`，输出是 `bf16[8, 1024, 16384]`。我知道（因为这是我写的代码）它是一个“4 路数据并行（DP）+ 2 路模型并行（MP）”分片 matmul 的局部视图，因此真实计算其实是：

**X:** `bf16[32, 1024, 8192]` \* **W<sub>in</sub>**: `bf16[8192, 32768]` -> **Tmp**: `bf16[32, 1024, 32768]`

**预计要多久？**首先，每个数据并行 shard 的 batch size 是 `8 * 1024 = 8192`，因此我们应该稳稳算力受限。这里跑在 8 个 TPUv2 core 上（Google Colab 免费提供），所以预计耗时约 `2 * 32 * 1024 * 8192 * 32768 / (23e12 * 8) = 95.6ms`，而实际 profile 显示约 96ms，几乎一模一样。很好！说明 FLOPs 利用率非常高。

**那通信呢？**你会注意到第二个 matmul 末尾藏了一个小 fusion。点进去会看到：

```py
%fusion.1 = bf16[8,1024,4096]{2,1,0:T(8,128)(2,1)} fusion(bf16[8,1024,8192]{2,1,0:T(8,128)(2,1)} %fusion.31), kind=kCustom, calls=%all-reduce-scatter.1
```

它本质上就是一个小 ReduceScatter（对应的 Graph Viewer 如下）：

{% include figure.liquid path="assets/img/reduce-scatter-xprof.png" class="img-fluid" %}

我们期望它耗时多少？这里是在 TPUv2 4x2 上做 ReduceScatter，理论上只需要一次 hop，双向带宽约 1.2e11。数组大小是 `2*32*1024*8192`，并且 batch 轴按 4 路分片，因此每个 shard 是 `2*8*1024*8192=128MB`。于是预计耗时约 1.1ms。**实际呢？**profile 报 1.13ms。也就是说我们非常接近屋顶线！

**再看看 attention！**下面是 attention 部分的 profile：

{% include figure.liquid path="assets/img/attn-xprof.png" class="img-fluid" %}

我点开了 Q projection 这个 op，它使用的矩阵 $$W_Q$$ 的形状为 [d<sub>model</sub> = 8192, n<sub>heads</sub> = 32, d<sub>qkv</sub> = 256]。我们在 head 维度上做了 Megatron 分片。你可以试着做同样的练习：估算这些 op 理论上该花多久。

### Memory Profile（内存）

Memory Profile 能让你直观看到“内存随时间怎么变化”，这对排查 OOM 很有帮助。比如这里大约有 7.5GB 分配给模型参数，还有约 10GB 空余，因此还能往内存里塞更多东西。

{% include figure.liquid path="assets/img/memory-viewer.png" class="img-fluid" %}

## 练习题

**问题 1：**看看[这个](https://colab.research.google.com/drive/1LfLO3OTr-_MWFPxUN36KJ3cqH0BcAoli?usp=sharing) Colab/profile，找出哪里看起来“不对劲”，以及到底发生了什么。你能说清楚具体做了哪些计算、每个 op 分别在做什么吗？涉及的矩阵真实 shape 是多少、又是如何分片的？*建议先不看代码，只看 profile 先猜一遍。*

{% include figure.liquid path="assets/img/all-reduce-profile.png" class="img-fluid" %}

{% details 点此查看答案 %}

这是两次矩阵乘法，具体就是：

```py
def matmul(w1, w2, x):
  return jnp.einsum('wf,bf->bw', w2, jnp.einsum('fw,bw->bf', w1, x))
```

你会看到一个 reduce、两个大 fusion，以及一个 all-reduce。第一个大 fusion 是：

```%fusion.1 = bf16[4096]{0:T(1024)(128)(2,1)} fusion(bf16[4096,8192]{1,0:T(8,128)(2,1)} %param.1, bf16[8192]{0:T(1024)(128)(2,1)} %reduce.6), kind=kLoop, calls=%fused_computation.1```

它告诉我们每个 shard 的局部形状是 `bf16[8192] * bf16[4096, 8192] -> bf16[4096]`（沿 8192 维做 contraction）。再看最后的 AllReduce：`replica_groups=\{\{0,16,32,48,64,80,96,112\}, ...\}`，可以推断我们在做 8 路模型并行，因此真实 shape 是 `[8, 8192] * bf16[32768, 8192] -> bf16[8, 32768]`。

{% enddetails %}

**问题 2：**[前面那个 Transformer Colab](https://colab.research.google.com/drive/1_6krERgtolH7hbUIo7ewAMLlbA4fqEF8?usp=sharing)实现了一个简单的“伪 Transformer”。按 Colab 的说明跑起来，用 GSPMD 分片对朴素实现做一次 benchmark。每一部分各花多长时间？理论上该花多久？用了什么分片？试着把分片修好！*提示：用 `jax.lax.with_sharding_constraint` 来约束分片行为。修好后，你最多能吃到多少 MXU 利用率？*

作为参考，原始版本大约是 184ms/层，优化后的 profile 大约是 67ms/层。做完之后，再盯着 profile 看看，能不能只根据 profile 回答这些问题：

- 这是什么分片策略？
- batch size、$$d_\text{model}$$、$$d_\text{ff}$$ 分别是多少？
- attention 与 MLP 块各占了多少时间？
- 在屋顶线下，每个 op 理论上该占多少时间？

**注：**这道题写出来后，XLA 编译器又进化了。现在初版大约是 90ms/层，优化版只比它快约 10ms/层（80ms/层）。但依然值得动手玩一玩，看看你能不能再更好一点。

<h3 markdown=1 class="next-section">第 9 部分到这里结束。第 10 部分会深入讲 JAX 并行，请点 [这里](../jax-stuff)。</h3>
