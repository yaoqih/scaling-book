---
layout: distill
title: "如何理解 GPU"
description: "在 Google 我们当然爱 TPU，但 GPU 也同样精彩。本章会深入拆解 GPU：单卡里到底有哪些关键部件、卡与卡之间怎么连、这些硬件事实对 LLM 意味着什么——尤其是与 TPU 对照来看。GPU 架构很多（NVIDIA/AMD/Intel 等），但这里主要聚焦 NVIDIA GPU。本节建立在 <a href='https://jax-ml.github.io/scaling-book/tpus/'>第 2 部分</a> 和 <a href='https://jax-ml.github.io/scaling-book/training'>第 5 部分</a> 之上，建议先读那两章。"
date: 2025-08-18
future: true
htmlwidgets: true
hidden: false

section_number: 12

previous_section_url: "../conclusion"
previous_section_name: "第 11 部分：结语与延伸阅读"

next_section_url:
next_section_name: "全书完"

bibliography: main.bib

giscus_comments: true

authors:
  - name: Jacob Austin<sup>†</sup>
    url: "https://www.jacobaustin.org/"
    affiliations:
      name: <sup>†</sup>Google DeepMind
  - name: Swapnil Patil<sup>†</sup>
    url: "https://www.linkedin.com/in/swapnil-patil-5b47a068"
  - name:  Adam Paszke<sup>†</sup>
    url: https://x.com/apaszke
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope
    affiliations:
      name: <sup>*</sup>MatX

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: GPU 是什么？
    id: what-is-a-gpu
  - subsections:
    - name: 内存
      id: memory
    - name: GPU 参数速览
      id: summary-of-gpu-specs
    - name: 单卡层面：GPU vs. TPU
      id: gpus-vs-tpus-at-the-chip-level
    - name: "练习题 1：GPU 硬件"
      id: quiz-1-gpu-hardware
  - name: 网络互联
    id: networking
  - subsections:
    - name: 节点内
      id: at-the-node-level
    - name: "练习题 2：GPU 节点"
      id: quiz-2-gpu-nodes
    - name: 跨节点网络
      id: beyond-the-node-level
    - name: "练习题 3：跨节点网络"
      id: quiz-3-beyond-the-node-level
  - name: GPU 上的集合通信怎么跑？
    id: how-do-collectives-work-on-gpus
  - subsections:
    - name: 节点内集合通信
      id: intra-node-collectives
    - name: 跨节点集合通信
      id: cross-node-collectives
    - name: "练习题 4：集合通信"
      id: quiz-4-collectives
  - name: GPU 上 LLM 规模化的屋顶线
    id: rooflines-for-llm-scaling-on-gpus
  - subsections:
    - name: 数据并行
      id: data-parallelism
    - name: 张量并行
      id: tensor-parallelism
    - name: 专家并行
      id: expert-parallelism
    - name: 流水线并行
      id: pipeline-parallelism
    - name: 例子
      id: examples
    - name: 总结（TL;DR）
      id: tldr-of-llm-scaling-on-gpus
    - name: "练习题 5：LLM 屋顶线"
      id: quiz-5-llm-rooflines
  - name: 致谢与延伸阅读
    id: acknowledgements-and-further-reading
  - name: 附录
    id: appendix
  - subsections:
    - name: "附录 A：GB200 会带来什么变化？"
      id: appendix-a-how-does-this-change-with-gb200
    - name: "附录 B：更多网络细节"
      id: appendix-b-more-networking-details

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

## GPU 是什么？ {#what-is-a-gpu}

现代面向机器学习的 GPU（例如 H100、B200）大致可以抽象成：一堆擅长矩阵乘的计算核心（**Streaming Multiprocessor**，简称 **SM**）+ 一块很快的高带宽内存（**HBM**）。先看一张抽象结构图：

{% include figure.liquid path="assets/gpu/gpu-diagram.png" class="img-fluid" link="true" caption="<b>图：</b> H100 或 B200 GPU 的抽象布局。H100 有 132 个 SM，B200 有 148 个。我们在这里略宽泛地用“Warp Scheduler”来指一组 32 个 CUDA SIMD 核<i>以及</i>负责给它们派发工作的调度器。你会发现：它看起来跟 TPU 很像！" %}

每个 SM（很像 TPU 的 Tensor Core）主要包含：一个专门做矩阵乘的核心（很遗憾也叫 **Tensor Core**<d-footnote>GPU 的 Tensor Core 指 SM 内部“矩阵乘子单元”；而 TPU 的 TensorCore 是一个更上层的“组合体”，里面包含 MXU、VPU 等多个部件。</d-footnote>）、一个向量算术单元（叫 **Warp Scheduler**<d-footnote>NVIDIA 对它没有一个特别好的名字，所以我们只能在几个都不太合适的叫法里选一个相对还能用的。Warp Scheduler 主要负责把工作派发给一组 CUDA cores，但我们在这里用它来指代“控制单元 + 它控制的一组核心”。</d-footnote>），以及一个很快的片上缓存（**SMEM**）。和 TPU 不同，TPU 单芯片最多只有 2 个独立的 “Tensor Cores”，而现代 GPU 往往有 100+ 个 SM（H100 有 132 个）。每个 SM 的能力远弱于 TPU 的 Tensor Core，但整体更灵活。SM 基本彼此独立，所以 GPU 能同时跑几百个不同任务。<d-footnote>尽管 SM 彼此独立，但为了达到峰值性能，它们经常又不得不“协同”：因为所有 SM 共享一个容量受限的 L2 cache。</d-footnote>

我们以 H100 的单个 SM 为例，再把它拆细一点：

{% include figure.liquid path="assets/gpu/blackwell-sm.png" class="img-small" link="true" caption="<b>图：</b> H100 的一个 SM（来源：<a href='https://wccftech.com/nvidia-hopper-gh100-gpu-official-5nm-process-worlds-fastest-hpc-chip-80-billion-transistors-hbm3-memory/'>链接</a>）。图里可以看到 4 个<i>subpartition</i>：每个都有一个 Tensor Core、Warp Scheduler、寄存器文件，以及不同精度的一组 CUDA cores。底部的 “L1 Data Cache” 就是 256kB 的 SMEM。B200 看起来相近，但为了喂更“肥”的 Tensor Core，额外增加了大量 Tensor Memory（TMEM）。" %}

每个 SM 被切成 4 个几乎相同的象限，NVIDIA 叫它们 **SM subpartition**。每个 subpartition 里都有：一个 Tensor Core、16k 个 32-bit 寄存器、以及一个名为 Warp Scheduler 的 SIMD/SIMT 向量算术单元，它的 lane（ALU）在 NVIDIA 的术语里叫 **CUDA Core**。每个 partition 最核心的当然是 Tensor Core——它做矩阵乘，贡献了 SM 绝大多数 FLOPs/s——但其他部件也值得认识：

* **CUDA cores：** 每个 subpartition 里都有一组 ALU（CUDA cores），负责做 SIMD/SIMT 的向量算术。每个 ALU 通常每周期能做 1 次算术，比如 `f32.add`。<d-footnote>新一些的 GPU 支持 FMA（Fused-Multiply Add）指令，从严格意义上讲每周期算 2 FLOPs；NVIDIA 也会毫不客气地利用这个事实，把宣传的 FLOPs 翻倍。</d-footnote>每个 subpartition 有 32 个 fp32 core（另有更少的 int32 与 fp64 core），它们在同一周期执行同一条指令。像 TPU 的 VPU 一样，CUDA core 负责 ReLU、逐点向量运算、归约（求和）等。<d-footnote>历史上，在 Tensor Core 出现之前，CUDA core 才是 GPU 的绝对主角，用来做渲染（包括光线-三角形求交、着色等）。如今的游戏 GPU 上，CUDA core 仍承担大部分渲染工作，而 TensorCore 主要用于上采样（DLSS）：让 GPU 先以更低分辨率渲染（像素更少=工作更少），再用 ML 把它“补成高清”。</d-footnote>

* **Tensor Core（TC）：** 每个 subpartition 都有自己的 Tensor Core。它是一块专门的矩阵乘单元，类似 TPU 的 MXU。Tensor Core 贡献了 GPU 绝大多数 FLOPs/s（例如 H100：bf16 的 Tensor Core 约 990 TFLOPs/s，而 CUDA cores 约 66 TFLOPs/s）。
  * [990 bf16 TFLOPs/s](https://www.nvidia.com/en-us/data-center/h100/)：132 个 SM 以 1.76GHz 运行，意味着每个 H100 TC 每周期可做 `7.5e12 / 1.76e9 / 4 ~ 1024` 次 bf16 FLOPs，大概相当于一个 8x8x8 的 matmul。<d-footnote>NVIDIA 并不公开太多 Tensor Core 的硬件细节，所以这里更像推测而非定论——尤其是，它并不能说明 TC 具体是怎么实现的。我们知道：V100 是 256 FLOPs/TC/cycle；A100 是 512；H100 是 1024；而 B200 的细节尚未公开，但看起来很可能是 2048，因为 `2250e12 / (148 * 4 * 1.86e9)` 约等于 2048。更多细节可参考<a href='https://forums.developer.nvidia.com/t/how-to-calculate-the-tensor-core-fp16-performance-of-h100/244727'>这里</a>。</d-footnote>
  * 和 TPU 一样，GPU 也能用更低精度换更高吞吐（例如 H100 的 fp8 FLOPs/s 是 fp16 的 2 倍）。低精度训练或推理通常会显著更快。
  * 从 Volta 开始，每代 GPU 的 Tensor Core 都在变大（这篇文章写得很好：<a href='https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/'>链接</a>）。B200 的 Tensor Core 已经大到无法把输入完整放进 SMEM，所以 B200 引入了新的内存空间 TMEM。<d-footnote>在 Ampere 里，Tensor Core 可以由单个 warp 供数；到了 Hopper，它需要整个 SM（warpgroup）；到了 Blackwell，甚至需要 2 个 SM。Blackwell 的 matmul 也大到参数（尤其是 accumulator）塞不进寄存器/SMEM，于是 Blackwell 增加了 TMEM 来兜底。</d-footnote>

**CUDA core 比 TPU 的 VPU 更“灵活”：** 从 V100 起，GPU CUDA core 使用的是 SIMT（*Single Instruction Multiple Threads*，单指令多线程）编程模型，而 TPU 用的是 SIMD（*Single Instruction Multiple Data*，单指令多数据）。和 TPU VPU 的 ALU 类似，同一个 subpartition 里的 CUDA core 在同一周期必须执行同一个操作（比如一个 core 在做两个 float 相加，那么同组其他 core 也得做相加）。但和 VPU 不同的是：每个 CUDA core（在 CUDA 编程模型里就是一个 thread）都有自己的指令指针，可以独立“写程序”。当同一个 warp 里的线程发生分歧（divergence）要走不同分支时，你实际上会把两条分支都跑一遍，只是把不需要跑的线程 mask 掉。

{% include figure.liquid path="assets/gpu/warp-divergence.png" class="img-fluid" caption="<b>图：</b> warp divergence 示例（来源：<a href='https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf'>链接</a>）。白色区域表示至少一部分物理 CUDA core 在等待/空转。" %}

这让你能在“线程粒度”写非常灵活的代码，但代价是：如果 warp divergence 太频繁，性能会悄无声息地变差。线程在能访问的内存范围上也更灵活：VPU 只能在连续块上做向量运算，而 CUDA core 可以在寄存器里随机访问单个 float，并维护每个 thread 的私有状态。

**CUDA core 的调度也更灵活：** SM 的行为有点像多线程 CPU：它可以同时“驻留（resident）”许多程序（**warps**，每个 SM 最多 64 个），但每个 _Warp Scheduler_ 在同一时钟周期只会执行其中一个程序。<d-footnote>驻留在某个 SM 上的 warps 通常称为 “resident”。</d-footnote>Warp Scheduler 会在多个活跃 warp 之间自动切换，以隐藏访存加载等 I/O 操作的等待。相比之下，TPU 更接近单线程模型。

### 内存 {#memory}

除了计算单元，GPU 还有一套分层内存：最大的当然是 HBM（主显存），再往里是一层层更小但更快的缓存（L2、L1/SMEM、TMEM、寄存器文件）。

* **寄存器（Registers）：** 每个 subpartition 都有自己的寄存器文件，在 H100/B200 上包含 16,384 个 32-bit word（也就是每 SM `4 * 16384 * 4 = 256kiB`），主要给 CUDA cores 用。
  * 每个 CUDA core 同时最多只能用 256 个寄存器；所以虽然每个 SM 理论上可以驻留 64 个 warps，但如果每个 thread 都用满 256 个寄存器，那么最多只能放下 8 个 resident warps（`256 * 1024 / (4 * 32 * 256)`）。

* **SMEM（L1 cache）：** 每个 SM 都有 256kB 的片上缓存，叫 SMEM。它既可以被程序员当作“shared memory”显式控制，也可以被硬件当作片上 cache。SMEM 常用来存激活和 Tensor Core matmul 的输入。

* **L2 cache：** 所有 SM 共享一个相对大（约 50MB）的 L2 cache，用来减少对 HBM 的访问。<d-footnote>严格地说，L2 cache 被分成两半：在 H100 上，一半 SM 主要访问其中 25MB；两半之间还有一条链接，但带宽更低。</d-footnote>
  * 它的容量和 TPU 的 VMEM 差不多，但**速度慢得多**，而且也不可由程序员直接控制。这会带来一种“隔山打牛”的感觉：你得通过改变访存模式，间接让 L2 更好地命中。<d-footnote>L2 由所有 SM 共享，这会在事实上迫使程序员让 SM 的运行更“同步协调”，尽管从硬件模块化的角度它们本该彼此独立。</d-footnote>
  * NVIDIA 不公布 L2 带宽，但有人做过[实测](https://chipsandcheese.com/p/nvidias-h100-funny-l2-and-tons-of-bandwidth)：大约 5.5TB/s。它约为 HBM 带宽的 1.6 倍，但它是全双工，所以双向有效带宽更接近 3 倍。对比之下，TPU 的 VMEM 不仅容量约 2 倍，而且带宽高得多（约 40TB/s）。

* **HBM：** GPU 的主存，用来存权重、梯度、激活等。
  * HBM 容量从 Volta 的 32GB 一路涨到 Blackwell（B200）的 192GB。
  * HBM 到 CUDA/Tensor Core 的带宽常叫内存带宽：H100 大约 3.35TB/s，B200 大约 9TB/s。

### GPU 参数速览 {#summary-of-gpu-specs}

下面汇总一下近几代 GPU 的参数。注意：同一代 GPU 的不同 SKU（或不同机型）在 SM 数、频率、FLOPs 上可能略有差异。先看容量参数：

|  GPU  | 代号 |    时钟频率    | SM 数/chip | 每 SM 的 SMEM | 每 chip 的 L2 | 每 chip 的 HBM |
| :---: | :--: | :------------: | :--------: | :-----------: | :-----------: | :------------: |
| V100  | Volta | 1.25GHz/1.38GHz |    80    |     96kB     |     6MB     |     32GB     |
| A100  | Ampere | 1.10GHz/1.41GHz |   108    |    192kB     |    40MB     |     80GB     |
| H100  | Hopper | 1.59GHz/1.98GHz |   132    |    256kB     |    50MB     |     80GB     |
| H200  | Hopper | 1.59GHz/1.98GHz |   132    |    256kB     |    50MB     |    141GB     |
| B200  | Blackwell |      ?       |   148    |    256kB     |   126MB     |    192GB     |

所有代 GPU 每个 SM 都有 256kB 的寄存器存储。Blackwell 还每个 SM 额外增加了 256kB 的 TMEM。再看 FLOPs 与带宽：

|  GPU  | 代号 | 每 chip 的 HBM 带宽 | 每 chip FLOPs/s（bf16/fp16） | 每 chip FLOPs/s（fp8/int8） | 每 chip FLOPs/s（fp4） |
| :---: | :--: | :-----------------: | :--------------------------: | :-------------------------: | :---------------------: |
| V100  | Volta |        9.0e11       |              —               |              —              |           —            |
| A100  | Ampere |       2.0e12       |            3.1e14            |           6.2e14            |           —            |
| H100  | Hopper |       3.4e12       |            9.9e14            |           2.0e15            |           —            |
| H200  | Hopper |       4.8e12       |            9.9e14            |           2.0e15            |           —            |
| B200  | Blackwell |      8.0e12       |            2.3e15            |           4.5e15            |         9.0e15         |

这里不列 B100，因为它没有大规模量产。<d-footnote>NVIDIA 的确做过 B100，但据传它们只短暂销售/生产过一段时间：因为一些设计缺陷导致它很难在不触发热/功耗降频的情况下跑到宣称的规格。</d-footnote>另外，某些参数也会随具体版本略有不同，因为 NVIDIA GPU 并不像 TPU 那样“型号统一”。

这里还有一张很实用的 GPU/TPU 组件对照表：

|              GPU              |     TPU     |              这是什么？              |
| :---------------------------: | :---------: | :----------------------------------: |
| Streaming Multiprocessor (SM) | Tensor Core |       核心“单元”，里面包含其他模块       |
|        Warp Scheduler         |     VPU     |         SIMD 向量算术单元（槽）         |
|           CUDA Core           |   VPU ALU   |              SIMD 的 ALU              |
|        SMEM（L1 cache）       |    VMEM     |         很快的片上缓存/片上内存          |
|          Tensor Core          |     MXU     |              矩阵乘单元               |
|        HBM（也叫 GMEM）       |     HBM     |      高带宽、大容量的主存/显存           |

### 单卡层面：GPU vs. TPU {#gpus-vs-tpus-at-the-chip-level}

GPU 最早是为游戏渲染而生；但从 2010 年代深度学习爆发开始，它越来越像“专用矩阵乘机器”——也就是越来越像 TPU。<d-footnote>深度学习浪潮之前，GPU（Graphics Processing Unit）基本就是干“图形学”的——主要是玩游戏。游戏里有大量由小三角形组成的 3D 物体，显卡要把这些三角形“光栅化”（rasterize）成 2D 图像，并以 30–60Hz 的频率刷新到屏幕（也就是帧率）。光栅化要把三角形投影到相机坐标系，并计算哪些三角形覆盖到哪些像素；这件事每秒要做几十亿次。更别说后续还要给像素着色：一个像素可能叠了好几层半透明三角形，需要把颜色合成起来。GPU 就是为了把这些工作跑得又快又灵活而设计的：渲染需要同时跑很多不同的工作负载（shaders），而且通常没有哪一种操作能长期占绝对主导。因此消费级“图形卡”也能做矩阵乘，但这并不是它们最初的主业。</d-footnote>某种程度上，这段历史解释了现代 GPU 为什么长成现在这样：它不是专门为 LLM/ML 设计的，而是一个通用加速器；硬件追求的“通用性”既是福也是祸。GPU 更常在新任务上“直接能跑”，相比 TPU 更不依赖编译器把事情做对；但也正因为运行时由硬件掌控的细节更多，想推到屋顶线、想搞清楚瓶颈在哪，往往更难。

**GPU 更“模块化”。** TPU 通常只有 1–2 个大的 Tensor Core，而 GPU 有几百个小 SM。同样地，每个 TPU TensorCore 里有一个很大的 VPU，它由 4 个可独立编程的 8x128 单元组成（合计 4096 个 ALU）；而 H100 则有 132 * 4 = 528 个独立 SIMD 单元，每个宽度 32（合计约 16k ALU）。下表是一个 1:1 的对照：

|              GPU              |           TPU            | H100 数量 | TPU v5p 数量 |
| :---------------------------: | :----------------------: | :------: | :----------: |
| SM (streaming multiprocessor) |       Tensor Core        |   132    |      2       |
|        Warp Scheduler         |        VPU slots         |   528    |      8       |
|        SMEM (L1 cache)        |           VMEM           |   32MB   |    128MB     |
|           Registers           | Vector Registers (VRegs) |   32MB   |    256kB     |
|          Tensor Core          |           MXU            |   528    |      8       |

这种模块化差异一方面让 TPU 更便宜、更容易理解，另一方面也把更多责任甩给编译器：TPU 只有单线程控制流，并且只支持以 VPU 宽度为单位的向量化指令；为了避免 pipeline 空转，编译器需要手工把内存加载、MXU/VPU 工作排得非常紧密。GPU 程序员则可以直接 launch 一堆不同 kernel，让它们在互相独立的 SM 上跑。反过来，GPU kernel 也可能表现很差：比如 L2 cache 被打爆、访存没 coalesce 等；由于太多运行时细节由硬件决定，幕后到底发生了什么并不容易推导。因此在不少场景下，TPU 反而能用更少的功夫、更容易跑到更接近屋顶线。

**历史上，单卡 GPU 往往更强（也更贵）**：单张 H200 的 FLOPs/s 接近 TPU v5p 的 2 倍，HBM 也约 1.5 倍。与此同时，在 Google Cloud 上，H200 的标价大约是 \\$10/小时，而 TPU v5p 大约 \\$4/小时。总体来看，TPU 更依赖把更多芯片通过网络连起来，而 GPU 更倾向于把“单芯片性能”做得更猛。

**TPU 的高速片上缓存更多。** TPU 的 VMEM（以及相关片上存储）通常比 GPU 的 SMEM（+TMEM）大得多，而且这块内存可以用来存权重与激活，让它们被极快地加载与复用。如果你能稳定地把权重存到（或预取到）VMEM，TPU 在 LLM 推理上会很吃香。

### 练习题 1：GPU 硬件 {#quiz-1-gpu-hardware}

下面这些题用来检验上面的内容。我们给出答案，但强烈建议你先别偷看，拿纸笔自己算一遍。

**问题 1 [CUDA cores]：** H100 有多少个 fp32 CUDA core（ALU）？B200 呢？这和 TPU v5p 的独立 ALU 数量相比如何？

{% details 点此查看答案 %}

**答案：** H100 有 132 个 SM；每个 SM 有 4 个 subpartition；每个 subpartition 有 32 个 fp32 CUDA core，所以总数是 `132 * 4 * 32 = 16896`。B200 有 `148` 个 SM，所以总计 `18944`。TPU v5p 有 2 个 TensorCore（通常通过 Megacore 连接）；每个 TensorCore 有一个 VPU，VPU 有 (8, 128) lanes，每个 lane 里有 4 个独立 ALU，因此总计 `2 * 4 * 8 * 128 = 8192` 个 ALU。它大约是 H100 向量 lane 数的一半，频率大致相当。

{% enddetails %}

**问题 2 [向量 FLOPs 估算]：** 单张 H100 有 132 个 SM，时钟为 1.59GHz（boost 可到 1.98GHz）。假设每个 ALU 每周期能做 1 次向量运算，那么每秒能做多少 fp32 向量 FLOPs？boost 后呢？这与 matmul FLOPs 相比如何？

{% details 点此查看答案 %}

**答案：** `132 * 4 * 32 * 1.59e9 = 26.9TFLOPs/s`。boost 后是 33.5 TFLOPs/s。这个数字只有 [spec sheet](https://www.nvidia.com/en-us/data-center/h100/) 上的一半，因为理论上一个周期可以做一次 FMA（fused-multiply-add），按 FLOPs 计数算 2 次；但多数情况下这并不真正有用。相比之下，Tensor Cores 的 bfloat16 matmul 可达 990 TFLOPs/s；如果忽略 FMA 这件事，Tensor Core 的 FLOPs/s 约是 CUDA core 的 30 倍。

{% enddetails %}

**问题 3 [GPU matmul 的算术强度]：** H100 的 fp16 matmul 峰值强度（intensity）是多少？B200 呢？fp8 呢？*这里的强度指：matmul FLOPs/s 与内存带宽的比值。*

{% details 点此查看答案 %}

**答案：** H100 的 fp16 峰值 FLOPs 是 990e12，带宽是 3.35e12 bytes/s，因此临界强度 `990e12 / 3.35e12 = 295`，和 TPU 的 240 差不多。B200 是 `2250e12 / 8e12 = 281`，也很接近。这意味着和 TPU 类似：在 matmul 里想进入算力受限区间，batch size 大概得有 ~280。

H100 和 B200 的 fp8 FLOPs 都恰好是 fp16 的 2 倍，因此峰值强度也翻倍，分别到 590 和 562。当然，如果考虑权重也会以 fp8 方式加载，从某种意义上“强度”又可以认为差不多不变。

{% enddetails %}

**问题 4 [matmul 用时估算]：** 用问题 3 的结论估算：单张 B200 上，一个 `fp16[64, 4096] * fp16[4096, 8192]` 的 matmul 大概要多久？`fp16[512, 4096] * fp16[4096, 8192]` 呢？

{% details 点此查看答案 %}

上面我们知道：batch size 低于 281 时是通信/带宽受限。因此第一个完全是带宽受限。需要读写 $2BD + 2DF + 2BF$ bytes（`2*64*4096 + 2*4096*8192 + 2*64*8192=69e6`），带宽 `8e12` bytes/s，所以大约 `69e6 / 8e12 = 8.6us`。实践里通常只能吃到一部分带宽，所以可能更接近 10–12us。把 batch 提到 512 后就完全算力受限了，于是 `T=2*512*4096*8192/2.3e15=15us`。同样，实际只能吃到一部分 FLOPs，所以可能更接近 20us。

{% enddetails %}

**问题 5 [L1/SMEM 容量]：** H100 的总 L1/SMEM 容量是多少？寄存器内存呢？这和 TPU 的 VMEM 容量相比如何？

{% details 点此查看答案 %}

**答案：** 每个 SM 有 256kB 的 SMEM 与 256kB 的寄存器内存，因此各自总量约 33MB（`132 * 256kB`），合起来约 66MB。现代 TPU 的 VMEM 大约 120MB，是它的两倍左右；但 TPU 的寄存器总量只有 256kB！TPU 的 VMEM 延迟也比 SMEM 更低，这也是为什么 TPU 上寄存器没那么“金贵”（溢出到 VMEM 的 spill/fill 成本不高）。

{% enddetails %}

**问题 6 [估算 B200 主频]：** NVIDIA 在[这里](https://resources.nvidia.com/en-us-blackwell-architecture)宣称 B200 的向量 fp32 算力为 80 TFLOPs/s。已知每个 CUDA core 在一次 FMA（fused multiply add）里每周期能做 2 FLOPs，请估算峰值主频。

{% details 点此查看答案 %}

**答案：** B200 有 `148 * 4 * 32 = 18944` 个 CUDA core，因此每周期最多 `18944 * 2 = 37888 FLOPs/cycle`。于是 `80e12 / 37888 = 2.1GHz`，很高但也算合理。B200 通常是液冷，所以更高主频也更站得住。

{% enddetails %}

**问题 7 [估算 H100 向量加法耗时]：** 用上面的数字估算：在单张 H100 上，把两个 `fp32[N]` 向量相加大概要多久？分别算 $T_\text{math}$ 与 $T_\text{comms}$。这个操作的算术强度是多少？如果你有条件，也可以在 PyTorch 或 JAX 里跑一跑 `N=1024` 与 `N=1024 * 1024 * 1024` 的实际用时，对比一下。

{% details 点此查看答案 %}

**答案：** 两个 `fp32[N]` 向量相加会做 N 次 FLOPs，需要加载 `4 * N * 2` bytes，并写回 `4 * N` bytes，总计 `3 * 4 * N = 12N` bytes。因此 `total FLOPs / total bytes = N / 12N = 1/12`，非常低。

上面算过：忽略 FMA，boost 时大约是 33.5 TFLOPs/s（且需要用满所有 CUDA core 才能接近）。对 `N=1024` 来说，最多只会用到 1024 个 CUDA core（约 8 个 SM），因此即使算力受限也会更慢（粗略讲可能慢 16 倍）。H100 的内存带宽是 3.35e12 bytes/s，所以硬件的峰值强度大约是 `33.5e12 / 3.35e12 = 10`。<d-footnote>有趣的是，近几代 GPU 的这个比值看起来基本不变：H100 是 33.5 / 3.5，B200 是 80 / 8。为什么会这样我也不确定，但确实挺耐人寻味。</d-footnote>因此这个向量加法会非常“通信受限”。它的运行时间就是：

$$T = \max(T_\text{comms}, T_\text{math}) = \frac{12 \cdot N}{\text{3.35e12}} = \frac{N}{\text{2.8e11}}$$

当 `N=65,536` 时，约 0.23us。实践里 JAX 里大约 1.5us，这很正常：此时主要是延迟受限。`N=1024 * 1024 * 1024` 时，屋顶线估算约 3.84ms，实测约 4.1ms，挺不错。

{% enddetails %}

## 网络互联 {#networking}

GPU 和 TPU 最大的差异之一就在网络互联上。我们在 TPU 章节里看到：TPU 通常用 2D/3D torus 互联，每个 TPU 只连它的邻居。这意味着两颗 TPU 之间发消息必须经过中间所有 TPU，并且迫使我们在 mesh 上使用“统一/规整”的通信模式。虽然某些场景下这挺不方便，但好处是：每颗 TPU 的链路数是常数，因此我们可以把 TPU pod 扩到非常大而不损失带宽。

GPU 则更像传统数据中心网络：一个层级化、树状的交换网络。通常以 8 张 GPU 为一组，称为 **node**（GB200 最高可到 72 张）。这些 GPU 通过 NVLink 在 1 hop 内高带宽互联；而多个 node 又通过每张 GPU 上的 NIC（网卡）用更低带宽的 InfiniBand（IB）或以太网组成更大的单元（称为 **SU**，Scalable Unit）；再往上还可以用更高层交换机把它连成更大的拓扑。<d-footnote>“node” 这个词很容易产生歧义：它既可以指 NVLink domain（也就是通过 NVLink 完全互联的一组 GPU），也可以指“挂在同一个 CPU host 下面的一组 GPU”。在 B200 之前，这两者通常重合；但在 GB200 NVL72 里，一个 NVLink domain 里有 72 张 GPU，而每个 host 仍然只连接 8 张 GPU。本文里我们用 node 指 NVLink domain，但这点确实有争议。</d-footnote>

{% include figure.liquid path="assets/gpu/superpod-diagram.png" class="img-fluid" caption="<b>图：</b> 一种典型 H100 网络示意图。8 张 GPU 通过 NVSwitch（也叫 NVLink switch）构成一个 node / NVLink domain；多个 node 通过交换式 InfiniBand 网络互联。H100 在 NVLink domain 内每张 GPU 约有 450GB/s 的出站（egress）带宽，而每个 node 向 IB 网络的出站带宽约为 400GB/s。" %}

### 节点内 {#at-the-node-level}

GPU node 是一个很小的单位：通常 8 张 GPU（GB200 可到 72），它们之间用 NVLink 实现“全互联、低延迟、高带宽”。<d-footnote>有人把 NVLink 形容成“加强版 PCIe”：延迟与协议开销都很低，但并不以大规模扩展/容错为目标；而 InfiniBand 更像以太网，用于更大、更复杂（且可能丢包）的网络。</d-footnote>每个 node 里会有多颗高带宽的 NVSwitch，把包在本地 GPU 之间交换。节点内的具体拓扑在不同代 GPU 上变化不少（比如每 node 的 switch 数），但对 H100 来说：每 node 有 4 颗 NVSwitch，每张 GPU 的 NVLink 数是 `5 + 4 + 4 + 5`（如下图）：

{% include figure.liquid path="assets/gpu/nvlink-nodes.png" class="img-fluid" caption="<b>图：</b> 从 Pascal（P100）开始，历代 node（NVLink domain）的演进。自 Volta（V100）起，我们通过一组交换机在 node 内实现了全互联。H100 node 有 4 个 NVSwitch，以 25GB/s 链路连到 8 张 GPU。" %}

在 Hopper（NVLink 4.0）这代，每条 NVLink 链路是 25GB/s 的全双工带宽<d-footnote>这里的全双工是指：两个方向各 25GB/s，互不干扰。你总共可以在链路上同时“跑”到 50GB/s，但任一方向最多 25GB/s。</d-footnote>（B200 是 50GB/s）。因此每张 GPU 向网络的全双工带宽是 `18 * 25 = 450GB/s`。巨大的 NVSwitch 最多有 64 个 NVLink 端口，所以一个 8xH100 node（4 个 switch）可处理的带宽上限是 `64 * 25e9 * 4 = 6.4TB/s`。下面是这些数字在不同代 GPU 上的变化：

| NVLink 代际 | NVSwitch 代际 | GPU 代际 | 每条 NVLink 带宽（GB/s，全双工） | 每 GPU 的 NVLink 端口数 | node 内 GPU↔GPU 带宽（GB/s，全双工） | node 大小（NVLink domain） | 每 node 的 NVSwitch 数 |
| :---------: | :-----------: | :------: | :------------------------------: | :---------------------: | :----------------------------------: | :------------------------: | :---------------------: |
|    **3.0**   |     **2.0**    |  Ampere  |                25                |           12            |                 300                  |             8              |           6             |
|    **4.0**   |     **3.0**    |  Hopper  |                25                |           18            |                 450                  |             8              |           4             |
|    **5.0**   |     **4.0**    | Blackwell |               50                |           18            |                 900                  |            8/72            |          2/18           |

Blackwell（B200）依然是 8 张 GPU 一个 node；而 GB200NVL72 则支持 72 张 GPU 的更大 NVLink domain。上表里我们同时给出了 8 张与 72 张两种系统的数字。

### 练习题 2：GPU 节点 {#quiz-2-gpu-nodes}

下面是一些关于网络互联的问答。我非常推荐你亲手把它们算一遍：因为这会迫使你把通信模式真正“想清楚”。

**问题 1 [H100 node 的总带宽]：** 一个 8xH100 node（4 个 NVSwitch）里，总带宽是多少？*提示：同时考虑 NVLink 与 NVSwitch 的带宽。*

{% details 点此查看答案 %}

**答案：** NVLink4 的 NVSwitch 每个有 `64 * 25e9 = 1.6TB/s` 的单向带宽；4 个 switch 就是 `4 * 1.6e12 = 6.4e12` 的交换机侧带宽。但每张 GPU 的单向出站带宽只有 450GB/s，所以 GPU 侧总共最多也就 `450e9 * 8 = 3.6TB/s`。两者取小，所以峰值带宽是 3.6TB/s。

{% enddetails %}

**问题 2 [二分带宽（bisection bandwidth）]：** 二分带宽定义为：把网络分成两半时，两边之间最小能提供的带宽。换句话说：把网络按任意方式对半切开，有多少带宽跨过切面？你能算出一个 8xH100 node 的二分带宽吗？*提示：二分带宽通常计入双向流量。*

{% details 点此查看答案 %}

**答案：** 任意对半划分都会使两边各有 4 张 GPU；每张 GPU 可以向另一半出站 `4 * 450GB/s`。计入双向流量后，跨切面的总流量是 `8 * 450GB/s`，也就是 3.6TB/s 的二分带宽。这也是 NVIDIA 在比如[这里](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)给出的数字。

{% enddetails %}

**问题 3 [AllGather 成本]：** 给定一个大小为 B bytes 的数组，在 8xH100 node 上一个（吞吐受限的）AllGather 大约要多久？请对 bf16[D<sub>X</sub>, F] 代入 `D=4096`、`F=65,536` 具体算一遍。*建议你在做题前先读一遍 TPU collectives 那一节（<a href='https://jax-ml.github.io/scaling-book/sharding/'>链接</a>）。先在这里想清楚，下一节我们会更深入聊 collectives。*

{% details 点此查看答案 %}

**答案：** 每张 GPU 单向出站 450GB/s，每张 GPU 持有 $B/N$ bytes（这里 `N=8`）。你可以想象：每张 GPU 轮流把自己的数据发给另外 $N-1$ 张 GPU，于是总共有 (N-1) 轮；每轮的通信时间是 $T_\text{comms} = B / (N \cdot W_\text{unidirectional})$，总时间：

$$T_\text{comms} = \frac{(N - 1) \cdot B}{N \cdot W_\text{unidirectional}}$$

近似就是 $B / (N \cdot W_\text{uni})$，也就是用二分带宽 $3.6e12$ 来估：$T \approx B / \text{3.6e12}$。

对题目给的数组，`B=4096 * 65536 * 2=512MB`，因此总时间 `536e6 * (8 - 1) / 3.6e12 = 1.04ms`。这个规模可能开始被延迟影响，所以实践中可能更慢（实际大约 1.5ms）。

{% enddetails %}

## 跨节点网络 {#beyond-the-node-level}

出了 node 之后，GPU 网络的拓扑就不那么“标准化”了。NVIDIA 提供了一套 [DGX SuperPod 参考架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)：用 InfiniBand 把比单个 node 更大的 GPU 集群连起来；但不同用户/云厂商会按自己的需求做定制。<d-footnote>例如，Meta 训练 LLaMA-3 的数据中心网络就和这套参考架构差别很大：他们用以太网、三层交换结构，并且顶层交换机是 oversubscribed 的。</d-footnote>

下面是一个“参考版” 1024 张 H100 的系统示意图：底层每个方框是一个 8xH100 node，包含 8 张 GPU、8 张 400Gbps 的 CX7 NIC（每 GPU 一张），以及 4 个 NVSwitch。

{% include figure.liquid path="assets/gpu/h100-superpod.png" class="img-fluid" caption="<b>图：</b> 1024 张 H100 的 DGX SuperPod 参考架构：128 个 node（有时是 127），每个 node 有 8 张 H100，通过 InfiniBand scale-out 网络互联。每 32 个 node（256 张 GPU）称为一个 Scalable Unit（SU）。leaf 与 spine 两层 IB 交换机提供了足够带宽，从而在 node 之间实现 full bisection bandwidth。" %}

**Scalable Units：** 每 32 个 node 组成一个 “Scalable Unit”（SU），它们挂在同一组 8 个 leaf InfiniBand 交换机下面。这个 SU 一共 256 张 GPU：每 node 有 4 个 NVSwitch；每 SU 有 8 个 IB leaf 交换机。图中的线缆都是 InfiniBand NDR（50GB/s 全双工），交换机是 64 口 NDR IB（每口也是 50GB/s）。*注意：IB 交换机的带宽是 NVSwitch 的 2 倍（64 个 400Gbps 端口）。*

**SuperPod：** 整个 SuperPod 会用 16 个顶层 “spine” IB 交换机把 4 个 SU 连起来，得到 1024 张 GPU。这样总共有 512 个 node 级 NVSwitch、32 个 leaf IB 交换机、16 个 spine IB 交换机，总计 512 + 32 + 16 = 560 个交换机。每组 256 张 GPU（32 个 node）有 8 个 leaf 交换机；所有 leaf 都连到所有 spine。

**我们有多少带宽？** 这张 InfiniBand 网络（也叫 “scale-out network”）的整体拓扑是 **胖树（fat tree）**。线缆与交换机的配置保证：在 node 之上有 full bisection bandwidth（这里每 node 400GB/s）。也就是说，如果你把 node 对半切开，每个 node 都能同时以 400GB/s 向另一半的 node 出站。更关键的是：这意味着在 scale-out 网络里，AllReduce 带宽应该大致是常数！虽然实际实现不一定这么做，但你可以想象：在 fat tree 上总能构造出一个包含所有 node 的 ring，然后在 ring 上做规约。

| 层级 | GPU 数 | 每单元交换机数量 | 交换机类型 | 每单元总带宽（TB/s，全双工） | GPU↔GPU 带宽（GB/s，全双工） | 胖树带宽（GB/s，全双工） |
| :--: | :----: | :--------------: | :--------: | :--------------------------: | :--------------------------: | :-----------------------: |
| Node  |   8   |        4         |    NVL     |            3.6               |             450              |           450            |
| Leaf  |  256  |        8         |     IB     |            12.8              |              50              |           400            |
| Spine | 1024  |        16        |     IB     |            51.2              |              50              |           400            |

对比之下，TPU v5p 每条链路的出站带宽约 90GB/s，3D torus 三个轴加起来约 540GB/s 出站带宽。它不是 point-to-point，所以只能用于受限、规整的通信模式，但它能给出更高的 TPU↔TPU 带宽，并且可以扩展到非常大的拓扑（至少可到 8960 张 TPU）。

GPU 的交换网络在理论上也可以通过增加更多交换机或更多层级扩展到任意规模，但代价是：更高延迟、更贵的交换机。

<p markdown=1 class="takeaway">**要点：**在 H100 node 内，每张 GPU 在胖树意义上有 450GB/s 的带宽；出了 node 之后，node↔node 带宽降到 400GB/s。这个差异对后面的通信原语会非常关键。</p>

**GB200 NVL72：** 最近 NVIDIA 推出了 GB200 NVL72：把 72 张 GPU 放进同一个 NVLink domain，并给到完整的 900GB/s GPU↔GPU 带宽。之后还能把这些 domain 通过 SuperPod 方式连成更大的集群，并提供按比例更高（9 倍）的 IB fat tree 带宽。拓扑示意图如下：

{% include figure.liquid path="assets/gpu/gb200-superpod.png" class="img-fluid" caption="<b>图：</b> 576 张 GPU 的 GB200 DGX SuperPod 示例。底层每个机柜包含 72 张 GB200 GPU。" %}

如果统计单个 node 的出站带宽（上图橙色线），可以得到：到 leaf 层的带宽是 `4 * 18 * 400 / 8 = 3.6TB/s`，比 H100 的 400GB/s 高 9 倍（这也符合 node 内 GPU 数量是 9 倍）。这意味着：node 级出站带宽的“临界值”被大幅抬高，而跨 node 的 collective 带宽确实可能比 node 内更低。更多讨论见[附录 A](#appendix-a-how-does-this-change-with-gb200)。

|   node 类型   | 每 node GPU 数 | 每 GPU 出站带宽 | 每 node 出站带宽 |
| :-----------: | :------------: | :-------------: | :--------------: |
|      H100     |       8        |      450e9      |       400e9      |
|      B200     |       8        |      900e9      |       400e9      |
|  GB200 NVL72  |      72        |      900e9      |      3600e9      |

<p markdown=1 class="takeaway">**要点：**GB200 NVL72 SuperPod 把 node 的规模和出站带宽都大幅提高，从而显著改变我们的屋顶线。</p>

### 练习题 3：跨节点网络 {#quiz-3-beyond-the-node-level}

**问题 1 [胖树拓扑]：** 基于上面 DGX H100 的图，计算整个 1024 GPU pod 在 node 层级的二分带宽。说明每条链路的带宽为什么选成这样，才能保证 full bisection bandwidth。*提示：同时算链路带宽与交换机带宽。*

{% details 点此查看答案 %}

**答案：** 我们逐层算：

* 首先，每个 node 有 8 根 400Gbps 的 NDR IB 线连到 leaf，因此每 node 到 leaf 的带宽是 `8 * 400 / 8 = 400 GB/s`。每个 leaf 交换机有 64 个 400Gbps 端口，因此总带宽是 3.2TB/s；但对一个 SU 来说，我们只用其中 32 个端口做 ingress，因此对 32 个 node 的总带宽是 `32 * 400 / 8 = 12.8TB/s`，折回每 node 仍是 400GB/s。
* 到 spine 层：每个 SU 通过 `8 * 16 * 2` 根 400Gbps NDR IB 线连到 spine，因此每 SU 到 spine 的带宽是 `8 * 16 * 2 * 400 / 8 = 12.8 TB/s`，折回每 node 仍是 400GB/s。spine 交换机有 16 个，每个 3.2TB/s，总计 `16 * 3.2 = 51.2 TB/s`；分摊到 128 个 node 仍是 400GB/s。

所以无论你怎么二分 node，二分后的两边之间都能提供每 node 400GB/s 的带宽。整个系统的每一层部件都刚好配置到能撑住这棵胖树。

{% enddetails %}

**问题 2 [扩到更大规模]：** 如果我们想训练 2048 张 GPU（而不是 1024），最简单/最合理的方式是什么？4096 呢？*提示：没有唯一正确答案，但尽量控制成本；注意端口数限制。NVIDIA 的这份文档可能有帮助：<a href='https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf'>链接</a>。*

{% details 点此查看答案 %}

**答案：** 一种做法是保持 SU 不变（32 个 node 挂在 8 个 leaf switch 下），然后多加 SU 并增加顶层 switch。2048 张 GPU 需要 8 个 SU；spine switch 数量也需要翻倍到 32 才能提供足够带宽。

问题是：leaf switch 只有 64 个端口，而上面那张图里端口已经用满。一个折中办法是：每个 spine 只用 1 根 400Gbps NDR 线（而不是 2 根），这样总带宽不变，但能省端口。

到 4096 张 GPU 时，我们会真正“端口不够用”，需要再加一层层级（更多 indirection）。NVIDIA 把这一层叫 “core switches”，他们的 4096 GPU 集群用 128 个 spine switch + 64 个 core switch。你可以自己算一下，会发现这样带宽是够的。

{% enddetails %}

## GPU 上的集合通信怎么跑？ {#how-do-collectives-work-on-gpus}

GPU 能做的 collectives 和 TPU 一样：ReduceScatter、AllGather、AllReduce、AllToAll。不同之处在于：GPU 的这些操作会因为“发生在 node 内（NVLink）还是跨 node（InfiniBand）”而有不同特性。这些 collectives 主要由 NVIDIA 的 [NVSHMEM](https://developer.nvidia.com/nvshmem) 与 [NCCL](https://developer.nvidia.com/nccl)（读作 “nickel”）库实现；NCCL 已开源在[这里](https://github.com/NVIDIA/nccl)。NCCL 会根据延迟需求与拓扑选择不同实现（细节见<a href='https://github.com/NVIDIA/nccl/issues/1415#issuecomment-2310650081'>链接</a>）。从这里开始，我们主要用一个在交换树形网络上“理论最优”的模型来讨论。

### 节点内集合通信 {#intra-node-collectives}

**AllGather / ReduceScatter：** 在 node 内做 AllGather 或 ReduceScatter，你可以像 TPU 一样用 ring：把 GPU 任意排成环，然后让数组的一部分沿环传一圈，每一跳都用满 GPU↔GPU 带宽。<d-footnote>也可以这样想：每张 GPU 把自己大小为 $\text{bytes}/N$ 的 shard 发给另外 $N-1$ 张 GPU，总通信量是 $(N - 1) * N * \text{bytes} / N$，算出来是同一个答案。</d-footnote>每跳的成本是 $T_\text{hop} = \text{bytes} / (N \cdot \text{GPU egress bandwidth})$，因此总成本：

$$T_\text{AG or RS comms} = \frac{\text{bytes} \cdot (N - 1)}{N \cdot \text{GPU egress bandwidth}} \rightarrow \frac{\text{bytes}}{\text{GPU egress bandwidth}}$$

你会发现它和 TPU 的结论完全一样。AllReduce 则仍然可以用 RS + AG 组合实现，因此成本约是上面的 2 倍。

{% include figure.liquid path="assets/gpu/all-gather.gif" class="img-fluid" caption="<b>图：</b> 带宽最优的 1D ring AllGather。对大小为 B bytes 的数组，它会让 B/X bytes 在顶层交换机上走 X-1 次。" %}

如果你更担心延迟（比如数组很小），也可以做树状规约：先两两 AllReduce，再四四 AllReduce，再八八 AllReduce，总共 $\log(N)$ 跳而不是 $N-1$ 跳；不过总通信量并不会变小。

<p markdown=1 class="takeaway">**要点：**在单个 node 内，对大小为 B bytes 的数组做 AllGather 或 ReduceScatter，通信成本大约是 $T_\text{comms} = B * (8 - 1) / (8 * W_\text{GPU egress}) \approx B / W_\text{GPU egress}$。理论上 H100 约是 $B/\text{450e9}$，B200 约是 $B/\text{900e9}$。AllReduce 若不开启 in-network reductions，则成本约为 2 倍。</p>

<b markdown=1 style="color: #57cf57;">随堂小测 1 [AllGather 时间]：</b> 8xH100 node、450 GB/s 全双工带宽下，AllGather(bf16[B<sub>X</sub>, F]) 大概要多久？令 $B=1024$、$F=16,384$。

{% details 点此查看答案 %}

**答案：** 总字节数是 $2 \cdot B \cdot F$，单向带宽是 450e9。因此粗估 $T_\text{comms} = (2 \cdot B \cdot F)/\text{450e9}$；更精确的写法是 $(2 \cdot B \cdot F \cdot (8 - 1))/(8 \cdot \text{450e9})$。代入得 $(2 \cdot 1024 \cdot 16384)/\text{450e9} \approx \text{75us}$，更精确约 $\text{65us}$。

{% enddetails %}

**AllToAll：** node 内 GPU 是全互联的，所以 AllToAll 就……很直观：每张 GPU 直接把数据发到目标 GPU。对于总计 B bytes 的数组，每张 GPU 持有 $B/N$ bytes，并向 $N-1$ 个目标各发 $B/N^2$ bytes，总通信时间：

$$T_\text{AllToAll comms} = \frac{B \cdot (N - 1)}{W \cdot N^2} \approx \frac{B}{W \cdot N}$$

对比 TPU：TPU 上的成本是 $B/(4W)$。因此在单 node 内，GPU 理论上能快 2 倍（$B/4W$ vs $B/8W$）。

对 MoE（Mixture-of-Experts）模型，我们常做 *稀疏/不规则（ragged）AllToAll*：保证输出维的 N 个 shard 里最多只有 $k$ 个非零，也就是 $T_\text{AllToAll} \rightarrow K[B, N]$（每个轴上最多 $k$ 个非零）。这样成本会按 $k/N$ 下降，整体大约是 $\min(k/N, 1) \cdot B/(W \cdot N)$。对 MoE 来说，非零位置通常是独立随机采样的，所以有一定概率实际少于 $k$ 个非零，于是期望更接近：
$$(N-1)/N \cdot \min(k/N, 1) \cdot B / (W \cdot N).$$
<d-footnote>严格的期望其实是：$$(1 - \left(\frac{Z - 1}{Z}\right)^K) \cdot \frac{Z - 1}{Z}$$（即 K 次掷骰子里“不同结果”的期望数量），但它和上面的近似非常接近。更多见附录。</d-footnote>

<b markdown=1 style="color: #c55404ff;">随堂小测 2 [AllToAll 时间]：</b> 8xH100 node、单向带宽 450 GB/s 下，AllToAll<sub>X->N</sub>(bf16[B<sub>X</sub>, N]) 大概要多久？如果已知 8 个里只有 4 个 entry 非零呢？

{% details 点此查看答案 %}

**答案：** 稠密情形下，成本是 $B \cdot (N-1)/(W \cdot N^2)$，也就是 $B/(W \cdot N)$。如果只有一半 entry 非 padding，可以发 $B \cdot (k/N)/(W \cdot N) = B/(2 \cdot W \cdot N)$，大约把成本砍半。

{% enddetails %}

<p markdown=1 class="takeaway">**要点：**在单个 node 内，对大小为 $B$ bytes 的数组做 AllToAll，通信成本大约是 $T_\text{comms} = (B \cdot (8 - 1)) / (8^2 \cdot W_\text{GPU egress}) \approx B / (8 \cdot W_\text{GPU egress})$。对 ragged（top-$k$）AllToAll，还会进一步降为 $(B \cdot k) / (64 \cdot W_\text{GPU egress})$。</p>

**实测：**下面是 8xH100 node 上 AllReduce 带宽的实测。Algo BW 是测得的带宽（bytes/runtime）；Bus BW 按 $2 \cdot W \cdot (8 - 1)/8$ 计算，理论上代表真实链路带宽。你会看到：我们确实能接近 370GB/s（低于宣称的 450GB/s，但也不算离谱）；不过这需要非常大的消息（每设备 ~10GB）才能接近。这说明：即使理论估算方向正确，要把它“跑出来”也需要足够大的消息。

{% include figure.liquid path="assets/gpu/gpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b> 8xH100 node（SHARP 关闭）上的 AllReduce 吞吐。蓝线是按 $2 * \text{bytes} * (N - 1) / (N * \text{runtime})$ 从实测数据反推的链路带宽。注意：即使数组大到每设备 10GB，我们也很难逼近宣称的 450GB/s。" %}

这在理论分析上是个真实的麻烦：比如对一个还算“合理大小”的数组做 AllReduce（例如 LLaMA-3 70B 的 MLP，大小是 `bf16[8192, 28672]`；如果做 8 路模型分片则是 `bf16[8192, 3584] = 58MB`），它的带宽只能到 ~150GB/s，而不是峰值 450GB/s。对比之下，TPU 在更小的消息规模就能接近峰值带宽（见附录 B）。

<p markdown=1 class="takeaway">**要点：**虽然 NVIDIA 宣称 H100 NVLink 带宽约 450GB/s，但实践里很难超过 370GB/s；做估算时要把这一点考虑进去。</p>

**In-network reductions：** 从 Hopper 开始，NVIDIA 的交换机支持 [“SHARP”（Scalable Hierarchical Aggregation and Reduction Protocol）](https://developer.nvidia.com/blog/advancing-performance-with-nvidia-sharp-in-network-computing/)，可以做 “in-network reductions”。也就是：*交换机自己*能做规约，并把结果 multiplex / multicast 给多个目标 GPU：

{% include figure.liquid path="assets/gpu/sharp-algorithm.png" class="img-fluid" caption="<b>图：</b> 不开 SHARP 的 AllReduce 理论成本是 2 倍，因为数据要“穿过每张 GPU 两次”。实测里，加速通常只有 ~30%（来自 NCCL 2.27.5）。" %}

从理论上看，这几乎能把 AllReduce 成本砍半：每张 GPU 把数据发到顶层交换机，交换机完成规约并广播结果，就不需要每张 GPU 出站两次；同时也能降低网络延迟。

$$T_\text{SHARP AR comms} = \frac{\text{bytes}}{\text{GPU egress bandwidth}}$$

注意这个式子没有 $1/N$ 的系数：因为每张 GPU 先出站 $B \cdot (N-1)/N$，再入站一份“部分规约”的本地 shard（$B/N$），完成剩余规约后再出站 $B/N$，最后入站完整结果（$B \cdot (N-1)/N$）；总入站刚好是 $B$。

但实践里，开 SHARP 的带宽提升大约只有 30%，而不是理论预测的 75%。也就是：有效 collective 带宽只到 ~480GB/s，并没有接近 2 倍。

{% include figure.liquid path="assets/gpu/sharp-all-reduce-cost.png" class="img-fluid" caption="<b>图：</b> node 内开启/关闭 SHARP 的 AllReduce algo 带宽实测。峰值吞吐提升约 30%，尽管从算法上看本应更接近 75%。" %}

<p markdown=1 class="takeaway">**要点：**理论上，NVIDIA SHARP（大多数 NVIDIA 交换机可用）可以把 AllReduce 的成本从约 $2B/W$ 降到 $B/W$；但实践里带宽提升只有 ~30%。由于 LLM 中“纯 AllReduce”并不算特别常见，因此它并没有想象中那么关键。</p>

### 跨节点集合通信 {#cross-node-collectives}

走出 node 后，成本会更微妙一些。对树状规约，你可以把它理解成“自底向上”：先在 node 内规约，再到 leaf 层规约，再到 spine 层规约——每一层都用类似算法。尤其对 AllReduce，你会发现这样做能减少总体通信量：因为 node 内 AllReduce 完后，往上只需要出站 $B$ bytes，而不是 $B \cdot N$。

**到底有多贵？** 一阶近似下，因为我们有 full bisection bandwidth，AllGather 或 ReduceScatter 的成本大致就是：buffer 的 bytes 除以 node 出站带宽（H100 上 400GB/s），*几乎与树的细节无关*：

$$T_\text{AG or RS comms} = \frac{\text{bytes}}{W_\text{node egress}} \underset{H100}{=} \frac{\text{bytes}}{\text{400e9}}$$

你可以把它想象成：我们在整个集群的 *所有 node* 上做一次 ring reduction。由于 fat tree 拓扑，我们总能构造一个 ring，并且保证任意两 node 之间都有 $W_\text{node}$ 的出站带宽，因此可以像在 ring 上做普通规约一样。node 内规约几乎不会成为瓶颈，因为 node 内带宽更高、延迟更低；不过一般地总成本仍是：

$$T_\text{total} = \max(T_\text{comms at node}, T_\text{comms in scale-out network}) = \max\left[\frac{\text{bytes}}{W_\text{GPU egress}}, \frac{\text{bytes}}{W_\text{node egress}}\right]$$

{% details 这里给出一个更精确的推导。 %}

更精确地说，我们等价在网络的每一层都做了一次 ring reduction；这些 reduction 可以在一定程度上重叠。因此：

$$T_\text{AG or RS comms} = \text{bytes} \cdot max_\text{depth i}\left[\frac{D_i - 1}{D_i \cdot W_\text{link i}}\right]$$

其中 $D_i$ 是第 $i$ 层的度（degree，也就是该层节点的 child 数），$W_\text{link i}$ 是把 child 连接到第 $i$ 层节点的链路带宽。

因此某个拓扑下可用的 AllGather/AllReduce 带宽大致是 $min_\text{depth i}(D_i \cdot W_\text{link i} / (D_i - 1))$。对上面的拓扑：

* **Node：** $D_\text{node}=8$（每 node 8 张 GPU），$W_\text{link}=450GB/s$，因此 AG 带宽 `450e9 * 8 / (8 - 1) = 514GB/s`。
* **Leaf：** $D_\text{leaf}=32$（每个 SU 32 个 node），$W_\text{link}=400GB/s$（8 条 400Gbps IB），因此带宽 `400e9 * 32 / (32 - 1) = 413GB/s`。
* **Spine：** $D_\text{spine}=4$（4 个 SU），$W_\text{link}=12.8TB/s`（来自上面 `8 * 16 * 2 * 400Gbps`），因此带宽 `12.8e12 * 4 / (4 - 1) = 17.1TB/s`。

因此整体 AG/RS 的带宽是 `min(514GB/s, 413GB/s, 17.1TB/s) = 413GB/s`（leaf 限制）。所以实践里 $T_\text{AG or RS comms} \approx B/\text{413GB/s}$：即使到最顶层，你仍然有约 413GB/s 的 AllReduce/AllGather 带宽。对带 SHARP 的 AllReduce，它会稍微低一点（~400GB/s），因为没有 $(N-1)/N$ 这个因子。但 450GB/s 与 400GB/s 足够接近，作为估算是可以用的。

{% enddetails %}

**其他 collectives：** AllReduce 若不开 SHARP，仍然是上面成本的 2 倍。NVIDIA 也卖支持 SHARP 的 IB 交换机，但并非所有数据中心都会配。AllToAll 跨 node 时变化更大，因为它不像 AllReduce 那样“层级化”地受益。若我们要让每张 GPU 把数据发给每一张 GPU，就无法利用 node 层的 full bisection bandwidth。对一个跨 $M=N/8$ 个 node 的 N 路 AllToAll，其成本：

$$T_\text{AllToAll comms} = \frac{B \cdot (M - 1)}{M^2 \cdot W_\text{node egress}} \approx \frac{B}{M \cdot W_\text{node egress}}$$

也就是说它的有效带宽更像 50GB/s，而不是 400GB/s：从单个 H100 node 内的 $B/(8 * \text{450e9})$，到跨 2 个 node 的 $B/(2 * \text{400e9})$，性能恶化超过 4 倍。

下面汇总一下 1024 GPU 的 DGX H100 SuperPod：

|   层级   | GPU 数 | 度（子节点数） | 交换机带宽（全双工，TB/s） | 线缆带宽（全双工，TB/s） | collective 带宽（GB/s） |
| :------: | :----: | :------------: | :------------------------: | :----------------------: | :---------------------: |
|   Node   |   8    |       8        |            6.4             |           3.6            |          450            |
| Leaf（SU） |  256  |       32       |            25.6            |           12.8           |          400            |
|  Spine  |  1024  |       4        |            51.2            |           51.2           |          400            |

这里我们用 “Collective Bandwidth” 表示：GPU 或 node 的有效出站带宽；它也等于 $\text{bisection bandwidth} * 2 / N$。

<p markdown=1 class="takeaway">**要点：**出 node 之后，对大小为 B bytes 的数组做 AllGather 或 ReduceScatter，成本大约是 $B/W_\text{node egress}$（在 H100 DGX SuperPod 上约 $B/\text{400e9}$）；AllReduce 若不开 SHARP 则约为两倍。整体拓扑是一棵胖树，目标是让任意两组 node 之间都能保持近似常数带宽。</p>

**当数组还沿另一条轴分片时的规约：**考虑一个规约操作：

$$\text{AllReduce}_X(A[I_Y, J]\ \{ U_X \})$$

也就是：沿 $X$ 做 AllReduce，但数组本身沿另一条轴 $Y$ 被分片了。在 TPU 上，这个操作相对未分片版本会按 $1/Y$ 缩小，因为每条轴发送的数据少了 $1/Y$。在 GPU 上，成本取决于哪条轴是“内层轴”（node 内 vs. node 间），以及每个 shard 是否跨越了多个 node。假设 $Y$ 是内层轴，数组总大小是 $\text{bytes}$，那么只有当 $Y$ 跨越多个 node 时，你才会真正获得 $Y$ 带来的整体加速：

$$T_\text{comms at node} = \frac{\text{bytes}}{W_\text{GPU egress}} \cdot \frac{1}{\min(Y, D_\text{node})}$$

$$T_\text{comms in scale-out network} = \frac{\text{bytes}}{W_\text{node egress}} \cdot \frac{D_\text{node}}{\max(D_\text{node}, Y)}$$

$$T_\text{total} = \max(T_\text{comms at node}, T_\text{comms in scale-out network})$$

其中 $D_\text{node}$ 是每个 node 的 GPU 数（node 的度）。你会发现：如果 $Y < D_\text{node}$，node 内成本变小了，但整体运行时间通常不变；而如果 $Y > D_\text{node}$，你会得到与“跨越 node 数量”成比例的加速。

如果要更精确地描述 tree 上的 ring reduction，一个一般规则是（假设 $Y$ 是内层轴）：

$$T_\text{AR or RS comms} = \text{bytes} \cdot \max_{\text{depth } i}\left[\frac{D_i - 1}{D_i \cdot \max(Y, S_{i-1}) \cdot W_{\text{link } i}}\right]$$

其中 $S_i$ 是树上第 $i$ 层以下子树的规模（例如 M * N * …）。它粗略表达的意思是：你跨越的 GPU/node 越多，可用带宽越大——但这个增益只在对应的那一层里体现。

**随堂小测 3 [沿两条轴分片]：**假设我们在单个 SU（256 张）上做 $\text{AllGather}_X(\text{bf16}[D_X, F_Y])$，其中 $Y$ 是内层轴。这个 AllGather 的时间如何表示成 $D$、$F$、$Y$ 的函数？

{% details 点此查看答案 %}

**答案：**分两种情况：$Y \le 8$ 和 $Y > 8$。当 $Y \le 8$ 时，我们仍然受 leaf switch 限制，因此仍是经典公式：$T_\text{comms} = 2DF \cdot (32 - 1) / (32 \cdot 400e9)$。当 $Y > 8$ 时，按上面的推导近似：

$$T_\text{comms} = \frac{2 \cdot D \cdot F \cdot 256}{Y \cdot \text{12.8e12}} = \frac{2DF}{Y \cdot \text{50GB/s}}$$

例如 `D=8192`、`F=32,768`：

{% include figure.liquid path="assets/gpu/sharded-all-gather-cost.png" class="img-fluid" caption="<b>图：</b> 当内层轴跨越更多 node 时，分片 AllGather 的理论成本变化。" %}

注意：如果你恰好做 8 路模型并行，node 内成本确实降低了 8 倍，但总体成本不变——也就是说它“免费”，但并不能改善总体带宽。

{% enddetails %}

<p markdown=1 class="takeaway">**要点：**当我们沿多条轴分片时，外层规约的成本会按“内层轴跨越的 node 数量”成比例降低。</p>

### 练习题 4：集合通信 {#quiz-4-collectives}

**问题 1 [SU 的 AllGather]：**只考虑一个 SU：它有 M 个 node，每个 node 有 N 张 GPU。做一次 AllGather 时，node 级交换机会精确入站/出站多少 bytes？顶层交换机呢？

{% details 点此查看答案 %}

**答案：**我们分步骤算：

1. 每张 GPU 向交换机发送 $B/MN$ bytes，因此入站总量是 $N \cdot B/MN = B/M$。
2. node 级交换机把完整的 $B/M$ bytes 出站到 spine。
3. node 级交换机从 spine 入站 $B \cdot (M - 1) / M$ bytes。
4. node 级交换机向每张 GPU 出站 $B - B/MN$ bytes，共 $N$ 次，因此总出站 $N(B - B/MN) = NB - B/M$。

所以 node 级交换机总入站是 $B$，总出站是 $BN$；因此瓶颈通常在出站，时间约为 $T_\text{AllGather} = BN / W_\text{node} = B/\text{450e9}$。

对 spine 交换机，算起来更简单：它需要把 $B/M$ 入站 M 次（总计 $B$），再把 $B(M-1)/M$ 出站 M 次（总计 $B(M-1)$）。因此成本是 $T_\text{AllGather} = B(M - 1) / (M \cdot W_\text{node}) = B(M - 1) / (M \cdot \text{400e9})$。

{% enddetails %}

**问题 2 [单 node + SHARP 的 AllReduce]：**考虑一个 node（每 node N 张 GPU）。开启 SHARP（in-network reductions）后，交换机在一次 AllReduce 中会精确入站/出站多少 bytes？

{% details 点此查看答案 %}

**答案：**同样分步骤：

1. 每张 GPU 发送 $B(N-1)/N$ bytes，所以交换机总入站是 $N \cdot B(N-1)/N = B(N-1)$。
2. 交换机累加部分和，然后给每张 GPU 回传 $B/N$ bytes，因此总出站是 $N \cdot B/N = B$。
3. GPU 在本地对残差做部分规约，再把它发回交换机：总入站还是 $N \cdot B/N = B$。
4. 交换机收齐所有 shard 后 multicast：向 $N$ 个目的地各发 $B(N-1)/N$，总出站 $B(N-1)/N \cdot N = B(N-1)$。

因此总入站与总出站都是 $B(N-1) + B = BN$ bytes。也就支持了“吞吐恰好是 $B/W_\text{egress}$”这个结论。

{% enddetails %}

**问题 3 [跨 node + SHARP 的 AllReduce]：**考虑一个数组 bf16[D<sub>X</sub>, F<sub>Y</sub>]，它在单个 node（N 张 GPU）上分片。AllReduce(bf16[D, F<sub>Y</sub>] { U<sub>X</sub> }) 大概要多久？你可以假设开启 in-network reductions。若跨越多个 node，这个结论会如何变化？

{% details 点此查看答案 %}

**答案：**我们可以在上题的思路上改：每张 GPU 先出站 $B(X-1)/XY$，交换机回传 $B/XY$，GPU 本地做残差规约后再出站 $B/XY$，交换机再回传 $B(X-1)/XY$。总入站/出站是 $NB/Y$，因此时间：

$$T_\text{comms} = \frac{NB}{Y \cdot N \cdot W_\text{link}} = \frac{2DF}{Y \cdot W_\text{link}}$$

所以会随 $Y$ 降低。

如果跨越多个 node，那么在 node 级交换机向上出站时必须发送所有 $B$ bytes，而不是 $B/Y$，因为需要保持每个 shard 分开。

{% enddetails %}

**问题 4 [spine 层 AllReduce 成本]：**沿用上题设定，但令 $Y=256$（此时 AllReduce 发生在 spine 层）。AllReduce 要多久？同样可以假设开启 in-network reductions。

{% details 点此查看答案 %}

**答案：**这会用到 spine 层夸张的带宽：4 个 node 上总带宽 25.6TB/s，因此 AllReduce 带宽是 6.4TB/s。开 SHARP 后，时间可以低到 `2 * D * F / 6.4e12` 秒。

{% enddetails %}

**问题 5 [2 node AllGather 成本]：**精确计算一个大小为 $B$ bytes 的 AllGather 在恰好 2 个 node 上的成本。*注意要算精确式子而不是近似，并同时考虑 node 内与 node 间的成本。*

{% details 点此查看答案 %}

**答案：**node 内有 $T_\text{comms} = B * 7/(8 * \text{450e9}) = B/\text{514e9}$；node 间则是 $T_\text{comms} = B*(2-1)/(2*\text{400e9}) = B/\text{800e9}$。所以真正瓶颈反而在 node 内，而不是 leaf 层！这也解释了例如 DeepSeek v3 为什么会做 2 路数据并行。

{% enddetails %}

## GPU 上 LLM 规模化的屋顶线 {#rooflines-for-llm-scaling-on-gpus}

现在我们来看前面这些内容最终要服务的目标：理解 GPU 上 LLM 规模化的屋顶线。这一节可以视为对 TPU 训练章节（<a href="../training">链接</a>）的补充。我们同样关心不同并行策略下，总 $T_\text{math}$ 与 $T_\text{comms}$ 的对比，并判断什么时候会出现 $T_\text{comms} > T_\text{math}$。和前面一样，我们只建模 MLP block：

$$\text{MLP}(x) \equiv x[B, D] *_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D]$$

其中 $B$ 是全局 batch size（**按 token 计**，也就是 $B = \text{batch size} \cdot \text{sequence length}$）。

先把上面的有效带宽表再贴一次（GPU 级与 node 级）：

|   node 类型  | 每 node GPU 数 | 每 GPU 出站带宽 | 每 node 出站带宽 |
| :----------: | :------------: | :-------------: | :--------------: |
|     H100     |       8        |      450e9      |       400e9      |
|     B200     |       8        |      900e9      |       400e9      |
|  GB200 NVL72 |      72        |      900e9      |      3600e9      |

**注意：**GPU 出站带宽与 node 出站带宽都会决定我们的屋顶线。我们用 $W_\text{collective}$ 泛指“当下这一步通信实际受限的那条带宽”（可能是 GPU 级，也可能是 node 级），取决于你的分片发生在 node 内还是跨 node。

下面我们像 TPU 那一节一样，分别讨论 **数据并行、张量并行、流水线并行、专家并行** 以及它们的组合。在本节剩余内容里，我们主要用 H100 的数字来做具体计算；GB200-NVL72 的屋顶线大体类似，但由于 node 出站带宽更大，有时反而会被 node 内瓶颈限制。

### 数据并行 {#data-parallelism}

如前所述，数据并行（DP）与 ZeRO 分片在反向里要么做一次权重 AllReduce，要么做 ReduceScatter + AllGather。两者成本相同，因此想让“纯数据并行 / FSDP（不开 in-network reductions）”保持算力受限，我们在每层、反向里、对大小为 X 的轴，有：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{X \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF}{W_\text{collective}}$$

因此当 $T_\text{math} > T_\text{comms}$ 时，需要 $B/(XC) > 1/W_\text{collective}$，也就是：

$$\frac{B}{X} > \frac{C}{W_\text{collective}}$$

其中 $W_\text{collective}$ 取决于你是在 node 内还是跨 node：

* **在 node 内**：每 GPU 的 token batch size 需要 > $\text{990e12}/\text{450e9} = 2200$。
* **在 SU 或 spine 层**：需要 > $\text{990e12}/\text{400e9} = 2475$。

这比 TPU 上高不少（TPU 上的数字约 850，且还是三轴并行的）。例如 LLaMA-3 在 16000 张 H100 上训练，如果想保持算力受限，batch 至少需要 40M tokens（他们实际用 16M）。DeepSeek v3 在 2048 张 H800（带宽更低，约 300GB/s）上训练，要求每 GPU 至少 $\text{990e12}/\text{300e9} = 3300$ tokens，也就是总 batch ~6.7M（他们实际用 4M）。

如果开启 in-network reductions 且只用纯 DP，理论上 AllReduce 带宽能翻倍，于是上述数字可以减半。但实践里收益更接近 30%，基本只能抵消“我们通常跑不到宣称带宽”的事实。而且纯 DP 本身很少是最优解，所以这点在现实里影响不大。

**MoE：**对 MoE（总共有 E 个专家，每 token 激活 k 个专家），通信/FLOPs 比更糟，变成：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot k \cdot BDF}{X \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot EDF}{W_\text{collective}}$$

也就是把每 GPU token batch size 的要求按 $E/k$ 放大：

$$\frac{B}{X} > \frac{E}{k} \frac{C}{W_\text{collective}}$$

例如某个 OpenAI 的 OSS 模型若 $k=4$、$E=128$，那么跨 node 的临界值会变成 `32 * 2475 = 79,200`，相当离谱。

**当 X 很小时会怎样？**如果只做 2 个 node 的数据并行，你能从 $(X-1)/X$ 的因子里获益：

$$T_\text{math} = \frac{2 \cdot 2 \cdot 2 \cdot BDF}{N \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot 2 \cdot DF \cdot (X-1)}{X \cdot W_\text{collective}}$$

其中 $X$ 是 node 数，$N=8X$ 是 GPU 总数。对稠密模型，这意味着 $B/N > \alpha \cdot (X-1)/X$，例如 $B/N > 1237$（相当于上面值的一半）。因此你会在实践里经常看到 “2 路数据并行”。

<p markdown=1 class="takeaway">**要点：**在 H100/B200 上，数据并行与 ZeRO 分片若想保持算力受限，每 GPU 需要约 2500 tokens 的 batch（假设完美重叠与 FLOPs 利用率）。对 MoE，这个值还要再乘 $E/k$（总参数/激活参数之比）。当数据并行规模很小（例如 2-way）时，临界 batch 会进一步降低。</p>

### 张量并行 {#tensor-parallelism}

张量并行需要对激活做 AllGather 与 ReduceScatter，并把它们和 MLP FLOPs 重叠。也就是说在前向里：

$$T_\text{math} = \frac{2 \cdot 2 \cdot BDF}{Y \cdot C}$$

$$T_\text{comms} = \frac{2 \cdot 2 \cdot BD}{W_\text{collective}}$$

要保持算力受限，需要：

$$Y < \frac{F \cdot W_\text{collective}}{C}$$

在 node 内，这大约是 $F/2200$；跨 node 则约 $F/2475$。以 LLaMA-3 的 $F \approx 28000$ 为例，这大约支持 11 路 TP（现实里一般向下取整到 8 路，也就是刚好一个 node）。像上面一样，如果恰好跨 2 个 node，带宽能额外翻倍，因此理论上可以到 16 路张量并行（$F > 2475 \cdot (Y - 8)$），极限能到 19 路左右。

<p markdown=1 class="takeaway">**要点：**当 TP 轴大小 $Y > F/2475$ 时就会通信受限，这通常把我们限制在“node 内 TP”，或最多“2 node TP”。</p>

### 专家并行 {#expert-parallelism}

前面说过：MoE 模型有 E 倍的权重，但 FLOPs 只增加 k 倍，使得数据并行更难。一个缓解办法是把权重沿专家维分片：$W_\text{in}[E_Z, D, F]$。做 MLP 时需要 2 次 AllToAll，把激活发到对应专家上。

如上所述，如果 AllToAll<sub>Z->k</sub>([B, D, k]) 跨越多个 node，成本近似是 $T_\text{AllToAll} = 2 \cdot B \cdot D \cdot (Z-8)/Z \min(8k/Z, 1)$。因此对纯专家并行：

$$T_\text{math} = \frac{4 \cdot B \cdot k \cdot D \cdot F}{Z \cdot C}$$

$$T_\text{comms} = \frac{4 \cdot B \cdot D \cdot (Z-8)}{W \cdot Z} \cdot \min\left(\frac{8 \cdot k}{Z}, 1\right)$$

我们要么需要 $k > Z/8$ 且 $F > \alpha \cdot (Z - 8)/k$，要么在 $Z \gg k$ 时满足 $F > 8\alpha$（其中 $\alpha=C/W$）。这给出两个可行区间：一种是专家并行规模不大（大约 2 node），并且 $F$ 较小；另一种是 $F$ 很大，此时 $Z$ 可以做得非常大（理论上可到 E 路）。

实践里两种都能看到：要么像 DeepSeek v3 那样 $F$ 很小，只做受限的跨 node 专家并行；要么模型 $F$ 很大，那么就可以在 TP 的同时做显著的跨 node EP。

<p markdown=1 class="takeaway">**要点：**若 $F < 8C/W_\text{node}$，专家并行通常只能跨 1–2 个 node，成本略低于 TP；若 $F > 8C/W_\text{node}$，则可以以较低成本做大量专家并行（最多可到 $E$ 个 node）。</p>

### 流水线并行 {#pipeline-parallelism}

流水线并行把层切到不同 node 上，通信成本极低：因为只需要每隔几层发送一次小 microbatch 的激活。历史上流水线会有 “pipeline bubbles”，但在新的 zero-bubble pipelining 调度下，通常可以显著缓解。

流水线的通信成本非常小：有 $N_\text{MB}$ 个 microbatch、$N_\text{stages}$ 个 stage 时，每跳通信时间 $T_\text{comms per hop} = 2BD/(W \cdot N_\text{MB})$，总共有 $N_\text{MB} + N_\text{stages} - 2$ 跳，因此：

$$T_\text{total PP comms} = \frac{2BD}{W \cdot N_\text{MB}} \cdot (N_\text{MB} + N_\text{stages} - 2)$$

$$T_\text{per-layer comms} \approx 1.5 \cdot \frac{2BD}{W \cdot N_\text{layers}}$$

由于还要除以 $N_\text{layers}$，这个值比其他方案小得多。换句话说：从通信角度看，流水线几乎是免费的。那为什么大家不全都用流水线？主要有几类原因：

(1) **代码复杂度：**流水线并不太适合自动并行框架（例如 XLA 的 GSPMD）。为了隐藏 bubble，它引入 microbatching，从而改变了程序结构；zero-bubble 调度还要求前向/反向复杂交错，进一步增加工程复杂度。

(2) **流水线会让数据并行与 FSDP 更难：**可能最关键的原因是：流水线和 FSDP/数据并行的相性不太好。尤其 ZeRO-3：它要求每个 microbatch 都 AllGather 权重；当每个 microbatch 只有 $B/N_\text{microbatches}$ tokens 时，很难摊平 AllGather 成本。并且在反向中，*我们直到某个 stage 的最后一个 microbatch 走完，才能对梯度做 AllReduce/ReduceScatter；这会导致大量无法重叠的通信时间。*

{% include figure.liquid path="assets/gpu/pipeline-bubble.png" class="img-fluid" caption="<b>图：</b> 一个 2 stage、2 microbatch 的流水线示例。F 表示某 stage 的前向，B 表示该 stage 的反向（成本约 2 倍）。G 表示数据并行的 AllReduce，它可能比单个 microbatch 还长得多。" %}

(3) **bubble 与 step 不均衡：**如上面那个（很差的）调度示例：bubble（也就是浪费算力）很容易出现。第 2 个 stage 在 step0 空转；第 1 个 stage 在 step2–3 空转；第 2 个 stage 在最后也空转。即使更精细的调度能缓解，它通常仍然会有 bubble。并且 stage 之间传激活是在关键路径上，会额外增加开销：

{% include figure.liquid path="assets/gpu/pipeline-transfer.png" class="img-fluid" caption="<b>图：</b> 一个流水线示意图：红色是传输代价。它会让两个 stage 的时间轴发生错位，从而扩大 bubble 开销。" %}

这些问题都有对应 workaround，但实现与维护成本很高；因此流水线仍是一种“通信很便宜，但工程很难”的方案。

**关于延迟的一个提醒：**前面提过，GPU 即使在相当大的消息上也很难吃满 AllReduce 带宽。这意味着：即使理论上我们能把专家并行的 AllToAll 扩到多个 node，实践里也可能连 50% 带宽都跑不到。因此我们倾向让 TP/EP 尽量跨更少的 node，以减少延迟开销。

### 例子 {#examples}

**DeepSeek 怎么做？**[DeepSeek V3](https://arxiv.org/abs/2412.19437) 用 2048 张 H800 训练，配置：

* 64 路专家并行（EP），跨 8 个 node
* 16 路流水线并行（PP）
* 2 路 ZeRO-1 数据并行（DP）

他们 steady-state 的 batch size 是 `4096 * 15360 = 62,914,560` tokens，约每 GPU 30k tokens。这个 batch 已经很大，但他们的模型也很稀疏（k=8、E=256），所以确实需要更大 batch。64 路 EP + 16 路 PP 意味着总计 1024 路模型并行，因此 AllReduce 会发生在 spine 层；同时因为数据并行只有 2 路，实践里带宽会有 $2/(2-1)=2$ 倍的优势。这也有助于把最终的数据并行 AllReduce 成本更好地重叠进最后的流水线阶段。

**LLaMA-3 怎么做？**LLaMA-3 在 16k 张 GPU 上用 16M tokens 的 batch（每 GPU 约 1k tokens）。他们做：

* node 内 8 路张量并行（TP）
* 16 路流水线并行（PP）
* 128 路 ZeRO-1 数据并行

这是稠密模型，因此总体上这些配置更“容易”。16 路 PP 会把数据并行 AllReduce 的成本降低 16 倍，从而降低临界 batch size。

### 总结（TL;DR） {#tldr-of-llm-scaling-on-gpus}

退一步，总结一下我们学到的关键点：

* **数据并行 / FSDP（ZeRO-1/3）要求每 GPU 约 2500 tokens 的本地 batch**，理论上 in-network reductions + 纯 DP 可以稍降一些。
* **张量并行在约 8 路以内还能算力受限**，但带宽不足以再扩太多，否则会通信受限；这基本把我们限制在单个 NVLink domain（单 node），除非用 GB200NVL72（node 内最多 72 张）。
* **任何跨 node 的模型并行都会进一步降低 FSDP 的成本**，因此我们常会混用 PP + EP + TP，让模型并行跨很多 node，从而压低 FSDP 的压力。
* **流水线并行在你能承受 zero-bubble 的代码复杂度、并且 batch 足够大（避免 DP 成为瓶颈）时很有效。**流水线通常让 ZeRO-3 变得很难（因为你得在每个 stage 都 AllGather），但 ZeRO-1 仍可行。

**从高层看，这给出了一套在 GPU 上分片大模型的配方：**

* 对相对小的稠密模型，只要 batch 足够大，激进 FSDP 非常好用；必要时叠一点流水线或张量并行。
* 对更大的稠密模型，常见有效组合是：1–2 node 的 TP + 多 node 的 PP + 纯 DP。
* 对 MoE，上面规则仍适用，但还可以做专家并行（通常优先于 TP）。若 $F > 8C/W_\text{node}$，可以做很多跨 node 的 EP；否则 EP 大多被限制在 ~2 node。

### 练习题 5：LLM 屋顶线 {#quiz-5-llm-rooflines}

**问题 1 [B200 屋顶线]：** B200 的 DGX SuperPod（**不是** GB200 NVL72）在 node 内带宽翻倍（900GB/s 出站），但 scale-out 网络带宽仍是 400GB/s（来源：<a href='https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html'>链接</a>）。FLOPs 见上表。这样会如何改变模型并行与数据并行的屋顶线？

{% details 点此查看答案 %}

**答案：** bfloat16 的 FLOPs/s 从 990 提到 2250 TFLOPs，是 2.25 倍；node 内带宽也翻倍，因此 node 内屋顶线大体不变。比如对 TP，临界强度变为 `2250e12 / 900e9 = 2500`，因此 $Y < F/2500$，只略微变宽（除非 node 规模也变大，否则帮助有限）。

但跨 node 时，由于带宽没有增加，反而更难保持算力受限。例如数据并行的临界 batch 会变成 `2250e12 / 400e9 = 5625`：GPU 的 FLOPs 大幅上涨，但带宽没变。

GB200（72-GPU node）通过增加 node 出站带宽缓解了这一点（来源：<a href='https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576'>链接</a>）。

{% enddetails %}

**问题 2 [如何分片 LLaMA-3 70B]：**考虑 LLaMA-3 70B：bfloat16 训练，Adam，优化器状态 fp32。

1. 仅为存下权重与优化器状态，至少需要多少张 H100？
2. 假设我们用 4096 张 H100 训练 15T tokens，并达到 45% MFU（Model FLOPs Utilization）。训练要多久？
3. LLaMA-3 70B 的 `F=28,672`，训练 batch 约 4M tokens。我们最多能做多少模型并行而不通信受限？在此基础上再加纯 DP，能否在 4k 张卡上保持算力受限训练？ZeRO-3 呢？如果加 8 路流水线呢？*注意：同时考虑通信成本与显存占用。*

{% details 点此查看答案 %}

1. 权重 2 bytes，优化器状态 8 bytes，因此至少 700GB。每张卡 80GB，至少需要 9 张 GPU（向上取整至少 2 个 8xH100 node）。这当然训练不动，也放不下梯度检查点，但它是一个下界。
2. 总 FLOPs 是 `6 * 70e9 * 15e12 = 6.3e24 bf16 FLOPs`。每 GPU `990e12` FLOPs；45% MFU 时相当于 1.8e18 FLOPs/s。因此总时长 3.5e6 秒，约 40 天。
3. node 内带宽 450GB/s，因此极限大约 `F/1995 = 28672/1995 = 14.372`。由于这还没跨 2 个 node，现实里通常最多做 8 路模型并行。
   1. 这会要求 512 路 DP。先看内存：模型只分片 8 路意味着 `700GB/8 = 87.5GB/GPU`，塞不进 80GB，因此不行。
   2. 若用 ZeRO-3 + 8 路 TP，则是 512 路 ZeRO-3。内存没问题，因为分得很狠。每 GPU batch 是 `4e6/4096 = 976`，很低，连纯 DP 的阈值都不到；而 ZeRO-3 还要搬权重，因此相当于阈值再翻倍，更不行。
   3. 若用 8 路流水线，每个模型并行 shard 会跨 8 个 node。我们上面看到这会把 leaf 层 AllGather 成本降低 8 倍，因此 leaf 层 AllReduce/AllGather 带宽会从 400GB/s 变成 `8 * 400GB/s = 3200GB/s`。屋顶线则是 `990e12/3200e9 = 309`，因此应该 OK！关键是把流水线实现得足够高效。

{% enddetails %}

**问题 3 [Megatron-LM 超参]：**看这张来自 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 仓库的图（他们展示了很高的 MFU）：

{% include figure.liquid path="assets/gpu/megatron-hparams.png" class="img-fluid" %}

注意他们的 sequence length 都是 4096。对 16B、70B、314B 三个模型，每 GPU 的 token batch size 分别是多少？假设数据并行是最外层轴、并且用 bfloat16 做规约，判断它们在理论上是算力受限还是通信受限？是否存在更优配置？

{% details 点此查看答案 %}

**答案：**先算每 GPU 的 batch：

* **16B**：`192 * 4096 / 192 = 4096` tokens/GPU
* **70B**：`384 * 4096 / 768 = 2048` tokens/GPU
* **314B**：`1536 * 4096 / 3072 = 2048` tokens/GPU

除了第一个，它们都在每 GPU ~2k tokens 左右，正好接近我们为 FSDP 算的临界阈值。我们算过基于 spine 层规约的阈值约为 2472 tokens/GPU；但对 70B 和 314B，由于它们分别有 16 路与 64 路的模型分片（PP+TP），spine 层带宽会分别提升 2 倍与 8 倍，因此它们在约 1k 与 300 tokens/step 时也能保持算力受限。

{% enddetails %}

## 致谢与延伸阅读 {#acknowledgements-and-further-reading}

本章非常依赖许多 GPU 专家的帮助，包括：

* Adam Paszke：帮助解释了 GPU kernel 编程的现实情况。
* Swapnil Patil：最早向我讲清楚 GPU 网络互联是怎么回事。
* Stas Bekman：指出 GPU 的实测表现经常与宣称规格不同。
* Reiner Pope：帮助澄清 GPU 与 TPU 在硬件层面的对比。
* Frédéric Bastien：对“单卡内部故事”给了非常细致的反馈。
* Nouamane Tazi：分享了他在 GPU 上训练 LLM 的经验，帮助改进屋顶线部分。
* Sanford Miller：帮助我理解 GPU 网络互联，以及 NVIDIA 规格与实际部署之间的差异。

关于 GPU 的好资料太多了，这里列一些我最喜欢的：

* [SemiAnalysis：NVIDIA Tensor Core 的演进史](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)：非常棒的一篇文章，讲 GPU 如何从游戏引擎变成 ML 加速器。
* [SemiAnalysis：Blackwell 性能分析](https://semianalysis.com/2024/04/10/nvidia-blackwell-perf-tco-analysis/)：理解下一代 NVIDIA GPU 很值得读。
* [H100 DGX SuperPod Reference](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)：读起来比较“干”，但对理解大规模 GPU 集群如何互联很有用。[这里](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576)是 GB200 系统的类似文档。
* [Hot Chips：NVLink Switch 讲座](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)：轻松有趣，讲 NVLink 与 NCCL collectives，尤其包含 in-network reductions。
* [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437)：一个很好的“大模型训练报告”例子，解释他们如何选择分片配置。
* [How to Optimize a CUDA Matmul](https://siboehm.com/articles/22/CUDA-MMM)：讲如何用 CUDA cores 实现高效 matmul，并从 cache coherence 的角度看问题。
* [HuggingFace Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：GPU 上 LLM 并行的指南，也部分启发了本章写法。
* [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)：更偏 GPU 与 PyTorch 的性能工程/屋顶线教程。
* [Cornell：Understanding GPU Architecture](https://cvw.cac.cornell.edu/gpu-architecture)：和本书类似的一份指南，更侧重 GPU 与 CPU 内部结构对比。

## 附录 A：GB200 会带来什么变化？ {#appendix-a-how-does-this-change-with-gb200}

Blackwell 引入了许多重大的网络变化，包括 NVLink 5：把 NVLink 总带宽翻倍到 900GB/s。B200 和 H100 一样仍是 8-GPU node，但 GB200 系统（B200 GPU + Grace CPU）把 NVLink domain 做大到 72 张（NVL72，理论上甚至可到 576）。更大的 NVLink domain 也会等效提升 node 的出站带宽，从而降低 node 之上的 collective 成本。

{% include figure.liquid path="assets/gpu/b200-node.png" class="img-small" caption="<b>图：</b> GB200 NVL72 的结构示意：18 个 switch + 72 张 GPU。" %}

在 node 内，这种带宽提升（450GB/s→900GB/s）影响不大，因为每张 GPU 的总 FLOPs/s 也翻倍了；屋顶线大体保持不变。不过由于 NVLink 的带宽更好，专家并行会更容易。

出了 node 之后变化更大。这里引用一张来自文档的 SuperPod 图：<a href='https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576'>链接</a>。

{% include figure.liquid path="assets/gpu/gb200-superpod.png" class="img-fluid" caption="<b>图：</b> 576 张 GPU 的 GB200 DGX SuperPod 示例。" %}

可以看到：每 node 的出站带宽提高到 `4 * 18 * 400 / 8 = 3.6TB/s`，相比 H100 的 400GB/s 提升巨大。由于每 chip 的 FLOPs 也翻倍了，这会把跨 node 的有效屋顶线提升约 4 倍。此时我们反而要开始担心：瓶颈是否会落在 node 内，而不是 scale-out 网络。

**Grace Hopper：**NVIDIA 也卖 GH200 与 GB200：把若干 GPU 与 Grace CPU 配对。例如 GH200 是 1 张 H200 + 1 颗 Grace CPU；GB200 是 2 张 B200 + 1 颗 Grace CPU。它的一个优势是：CPU 与 GPU 之间用满带宽 NVLink（NVLink C2C）连接，因此 CPU↔GPU 带宽很高，适合把参数 offload 到 host 内存。换句话说，对某张 GPU 来说，访问 host 内存的带宽与访问另一张 GPU 的 HBM 基本相同。

## 附录 B：更多网络细节 {#appendix-b-more-networking-details}

下面是 NVLink 4 switch 的结构示意：它总共有 64 个 NVLink4 端口（每个用 2 条物理 lane），内部有一个大的 crossbar 来做 lane 间交换。对比之下，TPU 用的是可动态重配置的光交换机（通过镜面阵列）。

{% include figure.liquid path="assets/gpu/nvlink4.png" class="img-fluid" caption="<b>图：</b> NVLink4 Switch 的更底层视图。" %}

在每一层，我们都可能被“链路带宽”或“交换机总带宽”卡住。

* **Node 层：**node 内有 4 个 NVSwitch，总带宽 `4 * 1.6TB/s = 6.4TB/s`；但 8 张 GPU 每张最多只向交换机出站 450GB/s，因此 node 内真正的峰值是 `450e9 * 8 = 3.6TB/s`（全双工）。
* **SU/leaf 层：**SU 层有 8 个交换机，用 1x400Gbps IB 把 32 个 node 全互联。node 向上出站总带宽 `8 * 32 * 400 / 8 = 12.8TB/s`；交换机侧总带宽 `8 * 1.6TB/s = 12.8TB/s`，两者一致。
* **Spine 层：**spine 层有 16 个交换机，用 2x400Gbps 链路连 32 个 leaf switch，因此 node 向上出站总带宽 `32 * 16 * 400 * 2 / 8 = 51.2TB/s`。但 16 个交换机给到的带宽只有 `16 * 1.6TB/s = 25.6TB/s`，因此这里交换机带宽成为瓶颈。

折算到每 GPU：node 内 GPU↔GPU 带宽 450GB/s；SU 层约 50GB/s；spine 层约 25GB/s。

**GPU 的 AllReduce 实测带宽：**

{% include figure.liquid path="assets/gpu/gpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b> 8xH100 集群（node 内、SHARP 关闭）的 AllReduce 带宽。" %}

TPU v5p 带宽（单轴）：

{% include figure.liquid path="assets/gpu/tpu-all-reduce-bw.png" class="img-fluid" caption="<b>图：</b> TPU v5p 4x4x4 集群（单轴）的 AllReduce 带宽。" %}

再看 AllGather 带宽：

{% include figure.liquid path="assets/gpu/gpu-all-gather-bw.png" class="img-fluid" caption="<b>图：</b> 8xH100 集群（node 内）的 AllGather 带宽。" %}

{% include figure.liquid path="assets/gpu/tpu-all-gather-bw.png" class="img-fluid" caption="<b>图：</b> TPU v5e 8x16 集群（单轴）的 AllGather 带宽。" %}

**关于 AllToAll 成本的更多细节：**

这里我们把近似 $\min(K / Z) * (Z - 1) / Z$ 与精确值 $(1 - ((Z - 1) / Z) ** K) * (Z - 1) / Z$ 做个对比。它们除了在 $Z$ 很小时有差别外，整体很接近。

{% include figure.liquid path="assets/gpu/all-to-all-approx.png" class="img-fluid" caption="<b>图：</b> ragged AllToAll 的近似成本与精确成本对比（随 shard 数变化）。" %}
