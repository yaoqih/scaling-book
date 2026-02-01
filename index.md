---
layout: distill
title: "如何扩展你的模型"
subtitle: "TPU 上大语言模型的系统视角"
# permalink: /main/
description: "训练大语言模型常常像在炼丹，但理解并优化性能其实并不玄学。本书希望把「把语言模型扩展到大规模」这门系统工程讲清楚：TPU（以及 GPU）如何工作、它们彼此怎样通信，LLM 在真实硬件上如何运行，以及在训练与推理时该如何做并行化，让模型在大规模下依然跑得高效。如果你也曾好奇“训练这个 LLM 要花多少钱”“我自己部署它需要多少显存/内存”“AllGather 到底是什么”，希望这本书能帮到你。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

giscus_comments: true

section_number: 0

previous_section_url: ""
previous_section_name: "第 0 部分：导言"

next_section_url: roofline
next_section_name: "第 1 部分：屋顶线"

bibliography: main.bib

citation: true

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
  - name: 全书结构
  - name: 章节链接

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
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }
---

{% include figure.liquid path="assets/img/dragon.png" class="img-fluid" %}

深度学习里依然有不少东西像“黑魔法”，但把模型跑得更快并不必然玄学——哪怕规模大到离谱也一样！从一块加速器到上万块芯片，有一些相当朴素的原则处处适用；搞懂它们，你就能做到很多实用的事：

- 粗略估算模型各个部分离理论上限还有多远。
- 在不同规模下更有把握地选择并行方案（把计算如何切到多设备上）。
- 估算训练与运行大型 Transformer 的时间与成本。
- 设计能吃到[特定](https://arxiv.org/abs/2205.14135)[硬件](https://arxiv.org/abs/1911.02150)[优势](https://arxiv.org/abs/2007.00072)的算法。
- 基于对瓶颈的清晰认识反推硬件设计，明确当前算法性能究竟被什么限制住。

**建议背景：**我们假设你对 LLM 与 Transformer 架构有基本认识，但不要求你了解它们在大规模下如何运作。你应该了解训练的基本概念，并且最好对 JAX 有一点点熟悉。入门材料可以看 Jalammar 的 [Transformer 图解](https://jalammar.github.io/illustrated-transformer/) 和 [原始 Transformer 论文](https://arxiv.org/abs/1706.03762)。另外也推荐看看 [这份阅读清单](conclusion#further-reading)，里面有不少值得追的同时期/后续资料。

**目标与反馈：**读完后，你应该能比较自信地判断：在某个硬件平台上，要跑一个给定大小的 Transformer，该选哪种并行方式；训练和推理大概会花多久。如果你没达到这个感觉，欢迎邮件或留言告诉我们哪里讲得不清楚——我们很想把它写得更好。

<p markdown=1 class="announce">你也许会喜欢新加入的 [第 12 节](gpus)：关于 NVIDIA GPU！</p>

### 为什么你该在意？

三四年前，我不觉得大多数 ML 研究者需要懂这本书里的内容。但今天，就连“<small>小</small>”模型也常常跑在硬件极限边缘：想做出新东西，你不得不把「大规模下的效率」当成研究的一部分。<d-footnote>历史上，ML 研究大致在“系统创新”和“软件工程化”之间来回摇摆：Alex Krizhevsky 当年为了让 CNN 跑快，不得不写一些“邪门”的 CUDA；但没过几年，Theano、TensorFlow 这类库就让你不必再亲手下场。也许这里也会重复同样的故事：几年后，书里这些内容都会被更高层的抽象包起来。但缩放定律把我们的模型长期推到硬件前沿，几乎可以肯定——在可预见的未来，做前沿研究会越来越离不开对「如何在大规模硬件拓扑上高效扩展模型」的理解。</d-footnote> **如果 benchmark 上涨 20% 的代价是屋顶线效率（roofline efficiency）掉 20%，那这 20% 往往没什么意义。** 许多看起来很有前景的架构最后夭折，要么是它们在大规模下根本跑不高效，要么是没人投入足够工程把它们“磨”到能跑得动。

**所谓“模型扩展（model scaling）”，目标是：训练或推理用的芯片数翻倍，吞吐量也近似线性翻倍。** 这叫做 “*strong scaling*（强扩展）”。增加芯片（并行）通常能缩短计算时间，但代价是芯片间通信也变多。当通信时间超过计算时间，我们就会变成“通信受限（communication-bound）”，强扩展随之失效。<d-footnote>当计算变快，你往往还会在单芯片层面撞上瓶颈：你那块崭新的 TPU/GPU 也许标称 500 万亿次运算每秒，但如果参数在内存里搬来搬去把它拖住，实际跑到十分之一也不稀奇。单芯片的计算能力、内存带宽与总内存之间的相互制约，是“扩展”故事里绕不开的主线。</d-footnote>如果我们足够理解硬件，就能提前预判这些瓶颈会在哪里出现，从而重新设计或调整模型去避开它们。<d-footnote>硬件设计师面对的是反问题：在尽量降低成本的同时，为算法提供“刚刚好”的算力、带宽与内存。你可以想象这种“协同设计（co-design）”有多烧脑：往往要提前 2～3 年押注算法会长成什么样，等第一批芯片真的做出来时才见分晓。TPU 在这场游戏里可谓大获全胜：矩阵乘法这类计算的一个独特之处在于，它几乎比任何其他算法都“更吃算力、少吃内存”（每字节会做很多 FLOPs），因此早期 TPU 的脉动阵列架构在 perf/$ 上明显优于当时的 GPU。TPU 从一开始就为 ML 工作负载而生；而 GPU 也在 Tensor Core 的推动下快速向这个方向演进。反过来想：如果神经网络没有真正起飞，或者在关键点上换了一条路线，以至于 TPU（天然比 GPU 更不灵活）接不住，那代价会有多高。</d-footnote>

*本书希望解释清楚：TPU（以及 GPU）硬件到底怎么工作？Transformer 架构又是如何为了适配当代硬件而演进的？我们希望它既能帮到设计新架构的研究者，也能帮到把现有 LLM 跑快的工程师。*

## 全书结构

全书结构大致如下：

[第 1 节](roofline)介绍屋顶线（roofline）分析，以及哪些因素会限制我们继续扩展：通信、计算与内存。[第 2 节](tpus)和[第 3 节](sharding)会详细讲 TPU 如何工作——既包括单颗芯片，也包括更关键的：当它们组成互联集群、芯片间链路带宽/延迟受限时，系统整体会发生什么。我们会回答诸如：

* 一个给定规模的矩阵乘大概该花多久？什么时候会被算力卡住，什么时候会被内存或通信带宽卡住？
* TPU 如何连成训练集群？系统每一段链路各自有多大带宽？
* 在多块 TPU 之间 gather、scatter 或重新分布数组，需要多长时间？
* 当矩阵在不同设备上的切分方式不同时，怎样才能高效相乘？

{% include figure.liquid path="assets/img/pointwise-product.gif" class="img-small" caption="<b>图：</b>来自 <a href='tpus'>第 2 节</a> 的示意图，展示 TPU 如何做逐元素乘法。根据数组大小与各段链路带宽的不同，我们可能会变成算力受限（能吃满硬件算力），也可能会变成内存受限（被内存加载拖住）。" %}

五年前，ML 架构百花齐放——ConvNet、LSTM、MLP、Transformer……但今天，我们几乎只剩 Transformer 了<d-cite key="transformers"></d-cite>。我们非常相信：值得把 Transformer 的每一个部件都搞清楚——每一块矩阵的精确尺寸、归一化发生在哪里、每一部分有多少参数和 FLOPs。<d-footnote>FLOPs（FLoating point OPs）指浮点运算量，本质上就是需要做多少次加法与乘法。很多资料会把 FLOPs 当成“每秒运算次数”的意思；本文会用 FLOPs/s 来明确表示“每秒 FLOPs”。</d-footnote>[第 4 节](transformers)会仔细推一遍“Transformer 数学”：训练与推理时，参数量和 FLOPs 怎么数。算清这些，才能估出模型要占多少内存、计算/通信各要花多少时间，以及注意力机制相对前馈块何时会开始变成主要开销。

{% include figure.liquid path="assets/img/transformer-diagram.png" class="img-fluid" caption="<b>图：</b>标准 Transformer 层示意图：每一次矩阵乘（matmul）都用圆圈里的小点表示。所有参数（不含归一化）用紫色标出。<a href='transformers'>第 4 节</a>会更详细地讲这张图。" %}

[第 5 节：训练](training)和[第 7 节：推理](inference)是本书的核心，我们会集中讨论一个根本问题：给定某个规模的模型和一定数量的芯片，我该如何并行化，才能尽量处在“强扩展”区间？问题看起来简单，答案却出奇复杂。大体上，把模型切到多芯片上主要有四类并行技术：**数据并行（data）**、**张量并行（tensor）**、**流水线并行（pipeline）**、**专家并行（expert）**；同时还有不少技术用来降低显存需求：**重计算（rematerialization）**、**优化器/模型分片（也叫 ZeRO）**、**主机卸载（host offload）**、**梯度累积（gradient accumulation）** 等。我们会在书里逐个讲清楚。

我们希望读完这些章节后，你能在新架构或新设置下自己做出选择。[第 6 节](applied-training)和[第 8 节](applied-inference)则是更贴近实战的教程：把这些概念应用到很流行的开源模型 LLaMA 3 上。

最后，[第 9 节](profiling)与[第 10 节](jax-stuff)会讲如何在 JAX 里落地这些想法，以及当事情跑偏时，如何做 profiling、debug。[第 12 节](gpus)是新增章节，也会深入讲 GPU。

全书过程中我们会穿插一些小问题，鼓励你自己动手算一算、推一推。你完全不必按顺序读、也不必读完所有章节。也欢迎随时反馈：目前这还是草稿，后续会持续修订。谢谢！

*特别感谢 James Bradbury 与 Blake Hechtman，他们推导与贡献了本书中不少关键想法。*

<h3 markdown=1 class="next-section">话不多说，先从 [第 1 节](roofline)（TPU 屋顶线）开始。</h3>

## 章节链接

*这套内容可能比必要的略长，但希望不会把你劝退。前三章是铺垫，如果你已经很熟可以跳过；不过它们会引入后续要用的记号与思路。最后三个部分更偏实用：聚焦真实模型在真实硬件上的训练与推理。*

**第一部分：预备知识**

* [**第 1 章：屋顶线分析速览**](roofline)。算法主要受三件事限制：计算、通信与内存。用它们可以粗略估算算法能跑多快。

* [**第 2 章：如何理解 TPU**](tpus)。TPU 怎么工作？这些特性会如何影响我们能训练/部署什么样的模型？

* [**第 3 章：分片矩阵与如何相乘**](sharding)。我们用最爱的算子——（分片）矩阵乘法——来讲清模型分片与多 TPU 并行。

**第二部分：Transformer**

* [**第 4 章：你需要的 Transformer 数学就这些**](transformers)。一次前向/反向，Transformer 要做多少 FLOPs？参数量怎么算？KV cache 有多大？这里会把这些账算清楚。

* [**第 5 章：训练时如何并行化 Transformer**](training)。FSDP、Megatron 分片、流水线并行……给定一定数量的芯片，怎样用最高效率训练某个规模、某个 batch size 的模型？

* [**第 6 章：在 TPU 上训练 LLaMA 3**](applied-training)。如果用 TPU 来训练 LLaMA 3，会怎么做？需要多久？要花多少钱？

* [**第 7 章：Transformer 推理全解**](inference)。模型训完还得“端上桌”——推理带来了新的约束：延迟，并且也会改写内存格局。我们会讲解解耦式（disaggregated）服务如何工作，以及该如何理解 KV cache。

* [**第 8 章：在 TPU 上部署 LLaMA 3**](applied-inference)。用 TPU v5e 部署 LLaMA 3 要多少钱？延迟与吞吐之间有哪些权衡？

**第三部分：实战教程**

* [**第 9 章：如何分析 TPU 代码性能**](profiling)。真实 LLM 从来不会像理论推导那样“干净”。本章会介绍 JAX + XLA 这套栈，并讲如何用 JAX/TensorBoard profiler 找到并修掉真实问题。

* [**第 10 章：用 JAX 在 TPU 上编程**](jax-stuff)。JAX 提供了一堆“看起来很魔法”的并行 API，但前提是你得知道该怎么用。这里有一些好玩的例子和推导题。

**第四部分：结语与附加内容**

* [**第 11 章：结语与延伸阅读**](conclusion)。收尾与推荐阅读：TPU 与 LLM 相关的更多材料。

* [**第 12 章：如何理解 GPU**](gpus)。加餐章节：GPU 如何工作、如何互联、以及它们的屋顶线与 TPU 有何不同。
