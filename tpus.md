---
layout: distill
title: "如何理解 TPU"
# permalink: /main/
description: "这一节会讲清楚 TPU 的工作原理、它们如何互联成多芯片系统以支撑训练与推理，以及这些硬件特性会怎样影响我们常用算法的性能。顺带也会给 GPU 用户一些很有用的内容！"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

# Anonymize when submitting

section_number: 2

previous_section_url: "../roofline"
previous_section_name: "第 1 部分：屋顶线"

next_section_url: ../sharding
next_section_name: "第 3 部分：分片"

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
  - name: TPU 是什么？
  - name: TPU 的网络互联
  - name: 核心要点
  - subsections:
    - name: TPU 参数
  - name: 练习题
  - name: 附录
  - subsections:
    - name: "附录 A：TPU 内部细节补充"
      id: appendix-a-more-on-tpu-internals
    - name: "附录 B：脉动阵列是怎么工作的？"
      id: appendix-b-how-does-a-systolic-array-work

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

<p markdown=1 class="announce">你可能也会喜欢读读新增的[第 12 节](../gpus)：NVIDIA GPU。</p>

## TPU 是什么？

**TPU 大体上就是：一个专门做矩阵乘法的计算核心（叫 TensorCore），再配上一摞高速内存（HBM，高带宽内存）<d-cite key="tpu_paper"></d-cite>。** 先看张图：

{% include figure.liquid path="assets/img/tpu-chip.png" class="img-fluid" caption="<b>图：</b> TPU 芯片的基本组成。TensorCore 是左侧的灰色大框，里面包含矩阵乘法单元（MXU）、向量处理单元（VPU）以及向量内存（VMEM）。" %}

你可以把 TensorCore 想成一台超擅长矩阵乘法的机器，不过它还负责几件值得注意的事。TensorCore 里主要有三块：

* **MXU**（Matrix Multiply Unit，矩阵乘法单元）是 TensorCore 的核心。对大多数 TPU 世代，它用脉动阵列（systolic array，详见 <a href="#appendix-b-how-does-a-systolic-array-work">附录 B</a>）每 8 个 cycle 做一次 `bfloat16[8,128] @ bf16[128,128] -> f32[8,128]` 的矩阵乘法<d-footnote>TPU v6e（Trillium）的 MXU 是 256x256，而更早的世代是 128x128。</d-footnote>。
  * 在 TPU v5e、1.5GHz 时，单个 MXU 大约是 `5e13` bf16 FLOPs/s。大多数 TensorCore 有 2 或 4 个 MXU，所以比如 TPU v5e 的 bf16 峰值大约是 `2e14`。
  * TPU 也支持更低精度、吞吐更高的 matmul（例如每颗 TPU v5e 芯片可以做到 `4e14` int8 OPs/s）。

* **VPU**（Vector Processing Unit，向量处理单元）负责更通用的数学运算，比如 ReLU 激活、向量之间逐点加/乘等；各种归约（求和）也在这里做。更多细节见 <a href="#appendix-a-more-on-tpu-internals">附录 A</a>。
* **VMEM**（Vector Memory，向量内存）是 TensorCore 里的片上 scratchpad，离计算单元很近。它比 HBM 小得多（例如 TPU v5e 上只有 128 MiB），但给 MXU 的带宽高得多。VMEM 有点像 CPU 的 L1/L2 cache：思路类似，但更大，而且主要由程序员显式控制。要让 TensorCore 对某个张量做计算，通常要先把数据从 HBM 复制到 VMEM。

**TPU 的矩阵乘法真的非常非常快。** 这基本就是它的本职工作，而且做得极好。[TPU v5p](https://cloud.google.com/tpu/docs/v5p#system_architecture) 是目前最强的 TPU 之一，它能做到 `2.5e14` bf16 FLOPs / 秒 / core，或者 `5e14` bf16 FLOPs / 秒 / 芯片。一个 8960 芯片的 pod 合起来就是 4 exaflops / 秒——这个量级已经是世界顶级超算的范畴了，而且 Google 还不止一套。<d-footnote>TPU（尤其是脉动阵列）之所以强，是因为矩阵乘法是少数能用 $O(n^2)$ 字节换来 $O(n^3)$ 计算量的算法之一。这让“普通”ALU 很容易被算力卡住，而不是被内存带宽卡住。</d-footnote>

上面的图里还有一些组件，比如 SMEM 和 scalar unit，它们主要用于控制流处理，会在 <a href="#appendix-a-more-on-tpu-internals">附录 A</a> 里简单提到；不理解它们也不影响大局。反倒是 HBM 很关键，而且也很直观：

* **HBM**（High Bandwidth Memory，高带宽内存）是一大块高速内存，专门存放 TensorCore 要用的张量。HBM 的容量通常是几十 GB（例如 [TPU v5e 有 16GiB 的 HBM](https://cloud.google.com/tpu/docs/v5e#system_architecture)）。

  * 计算需要某些张量时，数据会从 HBM 经过 VMEM（见下文）流入 MXU，结果再从 VMEM 写回 HBM。

  * HBM 与 TensorCore（经由 VMEM）之间的带宽叫 “HBM 带宽”（通常在 1–2TB/s 量级）。在内存受限（memory-bound）的 workload 里，它会直接决定你到底能跑多快。

**总体来说，TPU 上的操作都是流水线化并尽量重叠执行的。** 比如要做一次矩阵乘法 $X \cdot A \to Y$，TPU 会先把矩阵 $A$ 和 $X$ 的一些分块从 HBM 复制进 VMEM，再加载到 MXU，让它计算 $X$ 的 8x128 分块和 $A$ 的 128x128 分块；最后把结果分块写回 HBM。为了高效，matmul 会做成流水线：把 VMEM 的搬运与 MXU 的计算尽量重叠，让 MXU 不用干等内存，尽可能保持“算力受限（FLOPs-bound）”而不是“内存带宽受限”。

下面是一个从 HBM 做逐点乘法的例子：

{% include figure.liquid path="assets/img/pointwise-product.gif" caption="<b>图：</b> TPU 上做逐点乘法的动画：字节从 HBM 按块流出，局部结果也会流水线式写回，不需要等整个数组都物化出来。" %}

matmul 看起来几乎一样，只是它把数据送进 MXU 而不是 VPU/向量单元；而且 load/store 的顺序会不太一样，因为同一块权重会反复用于多个 activation 分块。你会看到数据分块流入 VMEM，再进入 VREG（向量寄存器），再进入向量单元，然后回到 VMEM 和 HBM。接下来你也会看到：一旦 HBM→VMEM 的加载速度慢于向量单元（或 MXU）的算力，你就会变成“带宽受限（bandwidth-bound）”，因为计算单元被“喂不饱”。

<p markdown=1 class="takeaway">**核心结论：**TPU 的抽象其实很简单：从 HBM 把权重搬进 VMEM，再从 VMEM 把数据送进脉动阵列；脉动阵列每秒能做大约 200 万亿次乘加。HBM↔VMEM 与 VMEM↔脉动阵列的带宽，决定了哪些计算能“跑得舒服”。</p>

**VMEM 与算术强度：** VMEM 虽然比 HBM 小得多，但它给 MXU 的带宽要高得多。结合我们在[第 1 部分](../roofline)讲过的屋顶线（roofline）：如果一个算法能把输入/输出都塞进 VMEM，就更不容易撞上通信瓶颈。尤其当一个计算的算术强度不高时，这一点会非常关键：VMEM 的带宽大约是 HBM 的 22 倍，因此从/向 VMEM 读写的 MXU 操作，只需要 10–20 左右的算术强度就有机会吃满峰值 FLOPs。换句话说：如果能把权重放在 VMEM 而不是 HBM 里，你的矩阵乘法在更小的 batch size 下也能维持算力受限；而一些“天生算术强度更低”的算法也能更高效。唯一的问题是：VMEM 实在太小了，往往很难装下。<d-footnote>有时我们会提 “VMEM 预取（prefetching）”，意思是提前把权重加载到 VMEM 里，用别的计算把加载开销“藏起来”。例如在普通 Transformer 里，我们有时能在 attention 计算期间预加载 feed-forward 的大权重，如果此时正被内存带宽卡住，这就能部分掩盖权重加载的时间。前提是权重要足够小，或者分片得足够细，才能把单层权重放进 VMEM，同时还得留出空间。</d-footnote>

{% include figure.liquid path="assets/img/tpu-bandwidth.png" class="img-fluid" %}

**一颗 TPU 芯片通常（但并非总是）由两个 TPU core 组成，它们共享内存，可以被当作一个更大的加速器**，峰值 FLOPs 也翻倍（这被称为 “megacore” 配置）。从 TPU v4 开始基本都是这样。更老的 TPU（TPU v3 及更早）两颗 core 各有各的内存，因此通常被视作两个独立加速器。偏推理的芯片（比如 TPU v5e）每颗芯片只有一个 TPU core。

{% include figure.liquid path="assets/img/cores.png" class="img-fluid img-small" %}

**芯片**以 **4 颗一组放在一个 “tray” 上**，并通过 **PCIe** 连接到 **CPU host**。这就是大多数读者最熟悉的形态：4 颗芯片（8 个 core，但通常当作 4 个逻辑 megacore）在 Colab 或单个 TPU-VM 里对外可见。对 TPU v5e 这样的推理芯片，每个 host 有 2 个 tray，但每颗芯片只有 1 个 core，因此是 8 颗芯片 = 8 个 core。<d-footnote>在 Cloud TPU VMs 上，每个 tray 会作为独立 VM 的一部分暴露出来，所以你又会看到“只有 4 个 core”。</d-footnote>

{% include figure.liquid path="assets/img/pcie.png" class="img-fluid" %}

**PCIe 带宽很有限：** 类似 HBM↔VMEM 链路，CPU↔HBM 的 PCIe 连接也有固定带宽，决定了你从 host 内存加载到 HBM（或反过来卸载）到底能有多快。比如 TPU v4 的 PCIe 带宽大约是单向 16GB/s，比 HBM 慢将近 100 倍。你确实可以把数据 offload 到 host（CPU）RAM 里，但速度并不快。

## TPU 的网络互联

**在一个 pod 里，芯片之间靠 ICI 网络互联。** 在更老的世代（TPU v2/v3）、推理芯片（比如 TPU v5e）以及 Trillium（TPU v6e）上，ICI（inter-chip interconnects，芯片间互联）把每颗芯片与其 4 个最近邻相连（边缘还有 wraparound link，形成 2D 环面）。TPU v4 和 TPU v5p 则与 6 个最近邻相连（形成 3D 环面）。注意：这些链接 **不经过 host**，而是芯片之间的直连。

{% include figure.liquid path="assets/img/ici-wraparound.png" class="img-fluid img-small" %}

环面结构把任意两点之间的最大距离从 $N$ 降到 $N/2$，通信自然快得多。TPU 还有一种 “twisted torus（扭曲环面）” 配置：把环面用类似莫比乌斯带的方式扭一下，进一步降低平均距离。

**ICI 互联的 TPU pod 可以非常大：** 最大的 pod 规模（称为 **superpod**）在 TPU v4 上是 `16x16x16`，在 TPU v5p 上是 `16x20x28`。这些大 pod 由可重配置的 `4x4x4` 芯片立方体拼出来，立方体之间通过[光学 wraparound 链路](https://arxiv.org/pdf/2208.10041)<d-footnote>光学交换机本质上就是一种可重配置的连接，其带宽与 ICI 相同；它的作用是让你在连接多个立方体时仍能保留 wraparound link。</d-footnote>互联，你可以通过重配置把它们拼成更大的拓扑。

{% include figure.liquid path="assets/img/tpu-rack.png" class="img-fluid" %}

你也可以申请更小的拓扑（比如 `2x2x1`、`2x2x2`），只是这些配置通常没有 wraparound。这个点很重要：没有 wraparound 时，大部分通信的耗时往往会接近翻倍。只要拓扑是完整立方体的倍数（比如 `4x4x4` 或 `4x4x8`），光学交换机就能提供 wraparound。<d-footnote>比如 `2x2x4` 并不会有 wraparound，因为 wraparound 来自光学交换机，而它只在完整立方体上可用。但 TPU v5e 的 8x16 会在长轴上有 wraparound，因为它不依赖可重配置的光学网络。</d-footnote>

{% include figure.liquid path="assets/img/subslices.png" class="img-fluid" %}

TPU v5e 与 Trillium pod 是单个 `16x16` 的 2D 环面：任何维度只要是 16，就会有 wraparound（所以 `8x16` 会在长轴上 wrap）。TPU v5e 与 v6e（Trillium）不能扩展到超过 16x16 的环面，但不同 pod 之间仍可以通过标准数据中心网络（DCN）通信，DCN 连接的是各个 TPU host。再次强调：维度小于 16 的拓扑可以申请，但不会有 wraparound。

{% include figure.liquid path="assets/img/more-subslices.png" class="img-fluid" %}

**这种“最近邻互联”是 TPU 和 GPU 的关键差异之一。** GPU 通过一层层交换机互联，尽量逼近“任意 GPU 之间都像点对点直连”的效果，而不是像 TPU 一样只做局部连接。通常同一节点内的 GPU（H100 是 8 张，B200 NVL72 甚至能到 72 张）会直接互联；更大的拓扑则需要每对 GPU 之间走 $O(\log(N))$ 次 hop。这样做的好处是：GPU 在少量 hop 内就能把数据发到任意目标；坏处是：NVLink 交换机很贵、布线复杂，而且随着规模变大更难扩展。TPU 的链路数与每设备带宽基本是常数，因此更便宜、更简单，也更容易扩展到更大的拓扑。更多见[这里](../gpus#networking)。

**ICI 相对 DCN 非常快，但仍然比 HBM 带宽慢。** 例如 [TPU v5p](https://cloud.google.com/tpu/docs/v5p#system_architecture) 的指标大致是：

* 每颗芯片的 HBM 带宽：`2.8e12` bytes/s（2.8 TB/s）。
* 每个轴的 ICI 带宽：`9e10` bytes/s（90 GB/s），每颗芯片有 3 个轴。<d-footnote>上面页面标的是 100 GB/s，与这里略有差异。ICI 链路的带宽会因具体操作而稍有不同；通常直接用本文数字就足够。</d-footnote>
* 每颗 TPU 的 DCN（出方向）带宽：`6.25e9` bytes/s（6.25 GB/s），通过每个 host 上的 1–2 个 NIC。<d-footnote>TPU v6e 是 12.5e9 bytes/s，v5e 是 3.125e9 bytes/s。</d-footnote>

这意味着：当我们把模型切到多颗芯片上时，得小心别让较慢的跨设备通信把 MXU 卡死。

**多 slice 训练：** 一组通过 ICI 互联的 TPU 叫一个 **slice**。不同 slice 之间可以用 DCN 互联（例如连接不同 pod 上的 slice）。由于 DCN 比 ICI 慢很多，我们应该尽量减少“等 DCN 数据”的时间。并且 DCN 是 host-to-host 的：要把 buffer 通过 DCN 从 TPU 发到 TPU，通常需要先经 PCIe 把数据搬到 host，再从 host 出网（egress），再在目标 host 入网（ingress），最后再经 PCIe 写进目标 TPU 的 HBM。

## 核心要点

* TPU 很“直给”：大多数情况下，你可以把它看成一个矩阵乘法单元连接着内存（超级快），再连接着 ICI 上的其他芯片（挺快），以及通过 DCN 连着整个数据中心（还算快）。

* 通信速度取决于几条链路带宽，按快到慢大致是：
  * HBM 带宽：TensorCore 与它对应的 HBM 之间。
  * ICI 带宽：TPU 芯片与其 4 个或 6 个最近邻之间。
  * PCIe 带宽：CPU host 与它挂载的一托盘芯片之间。
  * DCN 带宽：多个 CPU host 之间（通常指没有 ICI 直连的 host）。

* **在一个 slice 内，TPU 只通过 ICI 与最近邻相连。** 因此 slice 内两颗距离较远的芯片要通信，数据必须先在中间芯片上逐跳转发。

* **权重矩阵两维通常都要 pad 到至少 128**（TPU v6e 上是 256）才能把 MXU 填满（实际上更小的维度也会 pad 到 128）。

* **精度越低，矩阵乘法通常越快。** 在支持的世代上，TPU 的 int8 或 int4 FLOPs 通常能比 bfloat16 快大约 2 倍/4 倍；但 VPU 的运算仍然是 fp32。

* 想避免 TPU 的计算单元被通信拖慢，一个经验法则是：**让每条通道上的通信量大致与它的速度成比例**。

### TPU 参数

下面是一些芯片的具体数字：

| 型号                                       | Pod 规模 | Host 拓扑 | HBM 容量/芯片 | HBM 带宽/芯片（bytes/s） | FLOPs/s/芯片（bf16） | FLOPs/s/芯片（int8） |
| :----------------------------------------- | :------: | :-------: | :------------: | :----------------------: | :------------------: | :------------------: |
| <span class="nowrap-header">TPU v3</span>  |  32x32   |    4x2    |      32GB      |          9.0e11          |        1.4e14        |        1.4e14        |
| <span class="nowrap-header">TPU v4p</span> | 16x16x16 |   2x2x1   |      32GB      |          1.2e12          |       2.75e14        |       2.75e14        |
| <span class="nowrap-header">TPU v5p</span> | 16x20x28 |   2x2x1   |      96GB      |          2.8e12          |       4.59e14        |       9.18e14        |
| <span class="nowrap-header">TPU v5e</span> |  16x16   |    4x2    |      16GB      |          8.1e11          |       1.97e14        |       3.94e14        |
| <span class="nowrap-header">TPU v6e</span> |  16x16   |    4x2    |      32GB      |          1.6e12          |       9.20e14        |       1.84e15        |

这里的 Host 拓扑指的是“连接到同一个 host 的 TPU 布局”（例如 TPU v5e：一个 CPU host 通过 4x2 拓扑连接 8 颗 TPU）。互联数据如下：

| 型号        | ICI 带宽/链路（单向，bytes/s） | ICI 带宽/链路（双向合计，bytes/s） |
| :---------- | :----------------------------: | :-------------------------------: |
| **TPU v3**  |              1e11              |               2e11                |
| **TPU v4p** |             4.5e10             |               9e10                |
| **TPU v5p** |              9e10              |              1.8e11               |
| **TPU v5e** |             4.5e10             |               9e10                |
| **TPU v6e** |              9e10              |              1.8e11               |

之所以同时列出单向带宽与双向带宽（bidi），是因为单向带宽更贴近硬件本身，但在很多“完整 ring”的公式里更常出现双向带宽。<d-footnote>这里的双向（bidirectional）带宽指的是：一条链路在两个方向上同时发送时，单位时间能发送的总字节数；等价地，也可以理解成在某个轴上，一个 TPU 的总出向字节数（假设两条链路都能被高效利用）。这通常要求该轴上存在一个闭环（ring），也就是有 wraparound link。比如推理芯片（当某个轴完整到 16）或训练芯片（v*p，当某个轴是 4 的倍数）就会满足。我们倾向用双向带宽，因为它在涉及双向通信的计算里更常见。</d-footnote>

PCIe 带宽通常在每颗 TPU `1.6e10` bytes/s 左右（TPU v6e 是 `3.2e10`），而 DCN 带宽通常在每颗 TPU `6.25e9` bytes/s 左右（TPU v6e 是 `12.5e9`，TPU v5e 是 `3.125e9`）。

## 练习题

这些数字看起来有点“干”，但它们能让你做一些基本的屋顶线估算，从而快速判断模型性能大概会被什么卡住。我们做几道题来体会一下；在第 3 部分你还会看到更多例子。

**问题 1（给 LLM 延迟做下界）：** 假设你要从一个 200B 参数、bf16 的模型里采样，模型分在 32 个 TPU v4p 上。把全部参数从 HBM 喂进脉动阵列，最少要多久？*提示：用上面的数字。*

{% details 点此查看答案 %}

**答案：** 我们要加载 `sizeof(bf16) * 200e9 = 400e9` 字节，分到 32 颗芯片上就是每颗 `12.5e9` 字节。TPU v4p 的 HBM 带宽是 `1.23e12`，所以加载大约需要 10ms。

这很酷，因为它给“采样一步”的延迟提供了一个相当合理的下界：每一步采样都得把所有参数从 HBM 读一遍，因此不可能比 10ms 更快。实际中，在小 batch 的情况下，这个下界甚至接近可达。

{% enddetails %}

**问题 2（TPU pod 速算）：** 考虑一个完整的 TPU v5e pod。它总共有多少个 CPU host？多少个 TPU TensorCore？整个 pod 的总 FLOPs/s 是多少？总 HBM 是多少？对 TPU v5p pod 也做一遍同样的计算。

{% details 点此查看答案 %}

**答案：** 对 TPU v5e：pod 是 `16x16`，每个 host 是 4x2（8 颗 TPU），所以总 host 数是 `16*16 / 8 = 32`。TPU v5e 每颗 TPU 只有一个 core，因此总 TensorCore 数是 256。总 FLOPs/s 是 `16*16*2e14 = 5.1e16`（bfloat16）。每颗芯片 16GB HBM，所以总内存是 `256 * 16 = 4TB`。

对完整的 TPU v5p pod：pod 是 `16x20x28`，每个 host 是 2x2x1，因此总 host 数是 `(16*20*28) / (2*2) = 2,240`。TPU v5p 每颗芯片有两个 TensorCore，因此总 core 数是 `8960 * 2 = 17,920`。总 FLOPs/s 是 `8960 * 4.5e14 = 4e18`（bfloat16）。每颗芯片 96GB HBM，所以总内存是 `8960 * 96 = 860TB`。

{% enddetails %}

**问题 3（PCIe 算术强度）：** 假设我们被迫把一个大权重矩阵 $A$（类型为 $\text{bfloat16}[D, F]$）以及一批激活 $x$（类型为 $\text{bfloat16}[B, D]$）都存放在 host DRAM 里，并且想在它们上面做一次矩阵乘法。这个计算运行在单个 host 上，host 只挂了一颗 TPU v6e。你可以假设 $B \ll D$，并且 $F = 4D$（后面章节会解释这是为什么）。要让这次计算在 PCIe 这条链路上仍然是“算力受限”（而不是被 PCIe 带宽卡住），最小 batch size $B$ 至少要多大？假设 PCIe 带宽是 1.5e10 bytes / second。

{% details 点此查看答案 %}

**答案：** 我们需要做 $2BDF$ 次浮点运算；每颗芯片算力是 `9.2e14` FLOPs/s，因此计算耗时大约是 $2BDF / 9.2e14$ 秒。我们要从 DRAM 读入 $2DF + 2BD$ 字节，并写回 $2BF$ 字节。由于瓶颈在 PCIe 传输，我们传输耗时大约是 $2 \cdot (BD + DF + BF) / 1.5e10$ 秒。为了让计算耗时大于权重加载耗时（假设我们能把所有权重加载与计算完全重叠），我们希望

$$\frac{2BDF}{9.2e14} > \frac{2 \cdot (BD + DF + BF)}{1.5e10}.$$

利用 $B \ll D$ 和 $F = 4D$，可化简为

$$\frac{8BD^2}{9.2 \times 10^{14}} > \frac{8D^2}{1.5 \times 10^{10}}$$

也就是

$$B > \frac{9.2 \times 10^{14}}{1.5 \times 10^{10}} \simeq 61{,}000.$$

{% enddetails %}

**问题 4（一般 matmul 的延迟）：** 假设我们要把一个 int8 的权重矩阵 int8[16384, 4096] 乘上一个激活矩阵 int8[B, 4096]，其中 B 是未知的 batch size。先从 1 颗 TPU v5e 开始考虑：

1. 这个乘法作为 B 的函数，大概需要多久？*提示：可以分别估算从 HBM load 的时间与实际乘法的时间，看看谁在卡你。*
2. 如果我们把这个操作改成从 VMEM 跑（权重与激活都在 VMEM），又会作为 B 的函数需要多久？

{% details 点此查看答案 %}

**答案：**（1）需要做的浮点运算次数是 $2 \cdot 4096 \cdot 16384 \cdot B = 1.3 \times 10^{8} \cdot B$。因此 $T_{\text{math}} = (1.3 \times 10^{8} \cdot B) / 3.94 \times 10^{14}$ 秒。我们需要把 $16384 \cdot 4096 + 4096 \cdot B$ 字节从 HBM 搬到 VMEM，并把 $16384 \cdot B$ 字节从 VMEM 写回 HBM，因此 $T_{\text{comms}} = (6.7 \times 10^{7} + 2 \times 10^{4} \cdot B) / 8.1 \times 10^{11}$ 秒。假设通信与计算能尽可能重叠，那么总耗时近似是

$$\max\{T_{\text{math}}, T_{\text{comms}}\} = \max\left\{ \frac{6.7 \times 10^{7} + 2 \times 10^{4} \cdot B}{8.1 \times 10^{11}}, \frac{1.3 \times 10^{8} \cdot B}{3.94 \times 10^{14}} \right\}.$$

当 $\frac{6.7 \times 10^{7} + 2 \times 10^{4} \cdot B}{8.1 \times 10^{11}} < \frac{1.3 \times 10^{8} \cdot B}{3.94 \times 10^{14}}$ 时，我们会是算力受限；等价地就是 $B > 271$。这比我们在后面推导的 240 略大一点，因为这里把 $D$ 与 $F$ 的影响都完整算进去了。

（2）如果改成从 VMEM 读取，我们粗略认为 VMEM→MXU 的带宽是 HBM↔VMEM 的 22 倍。于是数据加载的分母从 8.1e11 变成 1.78e13，得到 $B > 11$。注意实际中我们不可能把全部 VMEM 带宽都用于加载 $W$，所以更现实的数字会接近 20。

{% enddetails %}

**问题 5（ICI 带宽）：** 假设我们有一个 TPU v5e `4x4` slice，要把一个 `bfloat16[8, 128, 8192]` 的数组从 `TPU{0,0}` 发送到 `TPU{3, 3}`。并且 TPU v5e 每 hop 的延迟是 $1\mu s$。

1. 最早什么时候第一字节能到达目的地？
2. 整个传输总共要多久？

{% details 点此查看答案 %}

**答案：** TPU v5e 是 2D 互联。因为 slice 只有 `4x4`（没有任何一条轴是 16），所以没有 wraparound。于是目标芯片有两个端口能接收数据，源芯片也有两个端口能发送数据。我们需要传输的数据量是 `2 * 8 * 128 * 8192 = 1.7e7` 字节。我们可以同时从两个端口传（例如一半向右、一半向下），因此等效带宽是 `2 * 4.5e10 = 9e10` bytes/s，传完整个数组大约需要 `1.7e7 / 9e10 = 188us`（假设受限于带宽）。在 `4x4` slice 里，从 $(0,0)$ 到 $(3,3)$ 需要 6 次 hop（因为维度小于 16 时没有 wraparound）。每 hop 延迟是 $1\mu s$，所以第一字节大约 `6us` 到达；总传输时间是 `188us`。

{% enddetails %}

**问题 6（整合题，有点难）：** 假设你有一个大矩阵 **A**：`int8[128 * 1024, 128 * 1024]`，它被均匀分片在一个 TPU v5e 4x4 slice 上，但每颗芯片都把自己的分片 offload 到各自 host 的 DRAM。现在你想把整个矩阵拷到 TPU{0,0} 上，然后把它乘上一个向量 `bf16[8, 128 * 1024]`。这个过程大概需要多久？*提示：用上面的数字。*

{% details 点此查看答案 %}

**答案：** 我们先把要做的事拆开。这个矩阵大约 16GB。根据上面的表，TPU v5e 的 host 拓扑是 4x2，所以一个 4x4 slice 一共是 2 个 host。矩阵均匀分片，因此每个 host 实际上持有矩阵的一半，也就是 8GB。我们要把这些分片都搬到 TPU{0,0}，大致有两个选择：

1. 先走 DCN 把数据搬过来，再用 PCIe 把完整的未分片矩阵装进 HBM；
2. 先把分片通过各自的 PCIe 链路加载到对应 TPU，再在 ICI 上做一次 gather，把数据聚到 TPU{0,0}，最后在 TPU{0,0} 上做 matmul。

显然（2）更好：DCN 相比 ICI 太慢了，而且我们更愿意利用多条 PCIe 链路并行加载，而不是只靠少数几条（比如 host 0 上的 8 条）。下面是系统的一部分示意图。注意：TPU 通过 ICI 与邻居相连（跨 host 也一样），每颗 TPU 通过 PCIe 接到它的 host CPU，而 host 之间则通过 DCN 互联。

{% include figure.liquid path="assets/img/challenge-problem.png" class="img-fluid img-small" caption="实际上每颗芯片都有一条独立的 PCIe 链路连到它的 host；为了清晰，这里只画了一条。" %}

现在我们逐块估算耗时：

1. **PCIe 加载**：我们要把 16GB 分别通过 16 条 PCIe 链路加载，每条链路带宽 `1.5e10` bytes/s，因此大约需要 66ms。

2. **ICI 拷贝**：此时每颗 TPU 有 `16GB / 16 = 1GB` 的数据。ICI 双向带宽是每条链路 `9e10` bytes/s；从上图可见，在这个拓扑下，TPU{0,0} 的 4 条 ICI 链路里只有 2 条在发挥作用。TPU{0,0} 需要沿着 2 个轴接收总共 15GB 的数据，每条链路单向带宽是 `4.5e10`，因此一个下界是 `15e9 / (4.5e10 * 2) = 167ms`。实际可能达不到，因为负载非常不均匀，但大概率在 2 倍以内。你会在第 3 部分看到：完整做一次 AllGather 的时间也大致是 `16e9 / (4.5e10 * 2)`，因此这个下界已经接近最优。

3. **HBM → MXU 加载**：最后做 matmul 时，需要把这 16e9 字节（再加上 bf16[8, 128 * 1024] 向量，约 2MB，可忽略）通过 HBM 带宽送进 MXU，耗时 `16e9 / 8.1e11 = 19ms`。

4. **FLOPs**：总 FLOPs 是

$$2 \cdot 8 \cdot 128 \cdot 1024 \cdot 128 \cdot 1024 = 2.7 \times 10^{11}.$$

TPU v5e 的 bf16 算力是 `1.97e14` FLOPs/s，因此计算耗时约 1.3ms。

把这些时间直接相加是一个上界；但由于 TPU 往往能把这些步骤重叠执行，你也可以把它当成一个流水线问题，整体受限于最慢的一段。若如此，则答案至少是 167ms；考虑到重叠不完美，更现实可能接近 200ms。

{% enddetails %}

<h3 markdown=1 class="next-section">第 2 部分就到这里！第 3 部分会讲分片与跨 TPU 通信，[点这里](../sharding)。</h3>

## 附录

### 附录 A：TPU 内部细节补充 {#appendix-a-more-on-tpu-internals}

这里我们会更深入地看 TPU 的内部运作。除非特别说明，我们会以 TPU v5p 的规格为例。

### VPU

VPU 是 TPU 的向量算术核心。它由一个二维 SIMD 向量机（**VPU**）和一组向量寄存器（**VREGs**）组成；VREG 用来给 VPU 与 MXU 提供数据。

**VREGs：** 每个 TPU v5p core 有 64 个 32-bit 的 VREG（TPU v4 是 32 个），因此每 core 的 VREG 总容量约为 `64 * 8 * 128 * 4 = 256kB`（整颗芯片 2 个 core，所以总量是 2 倍）。TPU v5p 每个 cycle 可以从 VMEM 加载 3 个寄存器，并向 VMEM 写回 1 个寄存器。

**VPU：** VPU 是一个形状为 `(8, 128)` 的二维向量算术单元：128 维被称为 lane 轴，8 维被称为 sublane 轴。TPU v5 上，每个 (lane, sublane) 对应 4 个相互独立的标准浮点 ALU。VPU 的大多数算术指令都能在一个 cycle 内在各 ALU 上执行（例如 vadd，即 vector add），指令延迟是 2 个 cycle；也就是说在 v5 上，每个 cycle 你都能从 VREG 中取出 4 对 f32 做加法。一个典型的 VPU 指令看起来像 `{v2 = vadd.8x128.f32 v0, v1}`，其中 v0、v1 是输入 VREG，v2 是输出 VREG。

每个 cycle，所有 lane 与 sublane 都以纯 SIMD 的方式执行同一段程序，但每个 ALU 可以执行不同的操作。因此我们可以在同一个 cycle 内同时做 1 条 vadd 和 1 条 vsub（它们各自对整块 VREG 操作，并把结果写到另一个 VREG）。

**小测验（算算 VPU 吞吐）：** 根据上面的信息，计算一下 TPU v5p 的 VPU 能做到多少向量 FLOPs/s？TPU v5p 的时钟频率约为 1.75GHz。

{% details 点此查看答案 %}

*答案*：每个 cycle，每个 core 可以在 `8 * 128` 个 ALU 上执行 4 条向量指令。因此整颗芯片的吞吐是 `8 * 128 * 4 * 2` FLOPs/cycle，换算到秒就是 `8 * 128 * 4 * 2 * 1.75e9 = 1.4e13 FLOPs/s`。注意这比 MXU 的 `2e14` FLOPs/s 小得多（大约 10 倍）。

{% enddetails %}

**归约（reduction）：** 一般来说，沿 sublane 维做通信或归约比沿 lane 维更容易。比如 VPU 支持一种 intra-lane shuffle 操作，能在大约 1 个 cycle 内在大小为 8 的轴上滚动。这可以用来高效做 sublane 维上的归约（依次 shuffle 4、2、1，再做 3 次逐点求和即可）。

跨 lane 的归约要难得多，需要用到一个独立硬件单元：XLU（cross lane unit）。它更慢也更“贵”。

**与 GPU 的类比：** 如果你熟悉 NVIDIA GPU：VPU 里的每个 ALU 类比于一个 CUDA core，而一个 VPU lane 类比于一个 “Warp Scheduler”（也就是通常 32 个 CUDA core 组成的 SIMD 计算组）。lane 内归约相对容易；但若要跨 lane，就至少要走 VMEM/XLU/SMEM 这些路径，速度会慢很多。更多见 [GPU 章节](../gpus)。

### 标量核心（Scalar Core）

标量核心是 TPU 的控制单元：它负责取指、派发所有指令，负责把数据从 HBM 搬进 VMEM，也能执行一些标量的元数据工作。由于标量核心是单线程的，一个副作用是：TPU 的每个 core 每个 cycle 只能创建一个 DMA 请求。

直观感受一下：一个标量核心要同时管一个 VPU（4096 个 ALU）、4 个 MXU、2 个 XLU，以及多组 DMA 引擎。这种“控制极少、算力极多”的不对称，是硬件效率的来源之一，但也限制了 TPU 做数据相关（data-dependent）向量化的能力。

### 附录 B：脉动阵列是怎么工作的？ {#appendix-b-how-does-a-systolic-array-work}

TPU 的 MXU 核心是一块 `128x128` 的脉动阵列（TPU v6e 上是 `256x256`）。当完全“喂满”时，这块阵列每 8 个时钟周期能完成一次 `bfloat16[8,128] @ bf16[128,128] -> f32[8,128]`<d-footnote>如果你不熟悉这个记法：它表示把一个元素类型为 bfloat16 的 `8x128` 矩阵与一个元素类型为 bfloat16 的 `128x128` 矩阵相乘，并把结果存入一个元素类型为 float32 的 `8x128` 矩阵。</d-footnote> 乘法。

* 从本质上讲，脉动阵列是一个 2D 的 `128x128`（也就是 `=16,384`）网格；每个格子都是一个能做乘加（multiply-add）的 ALU。
* 权重（**W**，也就是 `128x128` 的输入）从上方往下传（称为 RHS），输入（**X**，也就是 `8x128` 的输入）从左侧往右传（称为 LHS）。

下面是一个简化动画：把一组权重（蓝色）与一组激活（绿色）相乘。你会注意到：权重（RHS）会先沿对角线“部分装载”，然后激活也沿对角线送入。每一帧里，我们把重叠的绿色与蓝色单元相乘，与从上方传下来的累加值相加，然后把结果继续向下传一个单元。

{% include figure.liquid path="assets/img/systolic-array.gif" %}

下面是一个更通用的版本：展示输出如何从计算中被流式取出：

{% include figure.liquid path="assets/img/systolic-array2.gif" class="img-small" %}

下面这张图展示了如何在多个 RHS 和 LHS 阵列之间做流水线：

{% include figure.liquid path="assets/img/systolic-array-pipelining.png" class="img-fluid" %}

在权重（RHS）和激活（LHS）被装入时，会有一段初始的 pipeline bubble；过了这段“气泡”之后，就可以持续装入新的输入与权重，而不再引入额外气泡。

下面还有个不太好看的动画：bf16[2, 3] x bf16[3, 3] 的矩阵乘法。你可以把它想成用 2x3 的权重矩阵去乘一个 batch=1、size=3 的输入激活。它与前面的示意相比做了旋转，并且输入向右流出而不是向下流出，但大致结构是类似的。

{% include figure.liquid path="assets/img/systolic-array-bad.gif" class="img-small" %}

我们可以用这种方式高效流水线化去乘大矩阵，同时把 pipeline bubble 控制得不至于太大。不过要注意：矩阵的形状必须比 MXU 的边长更大（通常是 128x128）。一些 TPU（从 TPU v3 开始）有多个 MXU：TPU v3 是 2 个，TPU v4/5 是 4 个，因此你的分块维度需要大于 128 * MXU 数量。[这里](https://www.youtube.com/watch?v=sJltBQ4MOHA) 有个很不错的动画。

Trillium（TPU v6e）有 `256x256` 的脉动阵列，因此每个 cycle 能做 4 倍 FLOPs。这也意味着：你的张量维度需要再大一倍，才能把 MXU 充分利用起来。

[这篇博客](https://fleetwood.dev/posts/domain-specific-architectures#google-tpu) 也给出了一个固定权重矩阵的脉动阵列乘法动画，非常值得一看。
