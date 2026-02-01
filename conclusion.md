---
layout: distill
title: "结语与延伸阅读"
# permalink: /main/
description: "感谢你读到这里！本章收个尾，并补充一些延伸阅读。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 11

previous_section_url: "../jax-stuff"
previous_section_name: "第 10 部分：JAX 全解析"

next_section_url: "../gpus"
next_section_name: "第 12 部分：GPU"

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
  - name: "致谢"
  - name: "延伸阅读"
  - name: "反馈"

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
  .algorithm {
    padding: 10px;
    margin-top: 5px;
    margin-bottom: 5px;
    border-style: dashed;
    background-color: #fffaf2;
  }

  .algorithm li {
    margin-bottom: 0px;
  }
---

**感谢你读完全文，也恭喜你一路走到终点。**在收尾之前，先简单致谢几位贡献者：

## 致谢

这份文稿凝结了 Google DeepMind 许多同事的集体投入，我们想在这里简单致谢：

- James Bradbury、Reiner Pope 和 Blake Hechtman 最早推导并沉淀了本文稿中的许多关键想法，也很早就用“系统视角”去理解 Transformer。
- Sholto Douglas 写下了文稿的第一版并发起了项目，也为整套叙事主线定下了基调。
- Jacob Austin 牵头把第一版的粗略笔记打磨成更完整、更可读的成品，承担了大量编辑、排版与发布工作，并协调了其他作者的贡献。
- 大多数图和动画由 Anselm Levskaya 与 Charlie Chen 制作。
- Charlie Chen 撰写了推理章节，并绘制了大量推理相关插图。
- Roy Frostig 在发布、编辑以及项目推进的许多环节提供了帮助。

我们也要感谢许多在过程中提出关键反馈的人，尤其是 Zak Stone、Nikhil Sethi、Caitlin Stanton、Alek Dimitriev、Sridhar Lakshmanamurthy、Albert Magyar、Diwakar Gupta、Jeff Dean、Corry Wang、Matt Johnson、Peter Hawkins 等等。也感谢 Ruiqi Gao 在 HTML 排版方面的帮助。

**再次感谢大家！**

<p markdown=1 class="announce">离开前，你也许会喜欢新增的 [第 12 部分](../gpus)：关于 NVIDIA GPU！</p>

## 延伸阅读 {#further-reading}

相关写作还有很多，包括但不限于：

- [**TPU Deep Dive**](https://henryhmko.github.io/posts/tpu/tpu.html)：非常棒的 TPU 架构深度解析，气质上和本书很接近。
- [**Domain specific architectures for AI inference**](https://fleetwood.dev/posts/domain-specific-architectures)：从硬件与模型两个维度深入讨论 AI 推理的领域专用架构，风格与本书相近。
- [**A Domain-Specific Supercomputer for Training Deep Neural Networks**](https://dl.acm.org/doi/pdf/10.1145/3360307)：早期 TPU 经典论文之一，包含很多本文未覆盖的 TPU 项目细节。
- [**Making Deep Learning Go Brrrr From First Principles**](https://horace.io/brrr_intro.html)：更偏 GPU 与 PyTorch 的教程，讲 LLM 屋顶线与性能工程。
- [**Writing TPU Kernels with Pallas**](https://jax.readthedocs.io/en/latest/pallas/tpu/details.html)：如今 TPU 编程越来越离不开用 Pallas 写自定义 kernel；这组文章会讲怎么写 kernel，以及许多本文没展开的底层细节。
- [**How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog**](https://siboehm.com/articles/22/CUDA-MMM)：虽然是 GPU/CUDA 专题，但非常精彩，手把手展示如何把 CUDA matmul kernel 优化到接近 cuBLAS 水平；也很适合作为 TPU 与 GPU 差异的深挖入口。
- [**Distributed arrays and automatic parallelization**](https://jax.readthedocs.io/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)：JAX 并行 API 的很棒导读，适合把本文讨论的想法真正落地实现。
- [**Rafi Witten's High Performance LLMs 2024 Class**](https://github.com/rwitten/HighPerfLLMs2024)：我们前同事 Rafi 的 TPU 性能工程课程，课件都在 GitHub 上，许多内容比本文更深入。
- [**\[2211.05102\] Efficiently Scaling Transformer Inference**](https://arxiv.org/abs/2211.05102)：关于 Transformer 推理数学细节的论文，本文很多内容受其启发。
- [**Huggingface Ultra-Scale Playbook**](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：某种意义上算是本书的 GPU/PyTorch 对照版本，更深入讲 PyTorch 训练时的并行与省内存技巧。
- [**Transformer Inference Arithmetic**](https://kipp.ly/transformer-inference-arithmetic/)：不少观点与本文相近，并配有很好的插图。
- [**Stanford CS336 Slides and Videos**](https://stanford-cs336.github.io/spring2025/index.html#coursework)：斯坦福的一门好课，覆盖 LLM 训练与服务的很多细节，还有不错的练习题；作业 1 和 2 尤其相关。
- [**Stas Bekman's ML Engineering Handbook**](https://github.com/stas00/ml-engineering)：非常实战的 ML 基础设施指南，涵盖本文没展开的话题，比如云厂商谈判、集群管理，以及对 GPU 吞吐的经验测量。

这个领域依然非常需要更系统、更全面的写作，我们也希望这份文稿能鼓励更多人把它写清楚、讲明白。我们同样相信，这是一个很值得学习与研究的方向；很多时候，即便手头没有大量加速器硬件，你仍然可以做出扎实的进展。

## 反馈

欢迎留言或提出问题，帮助我们把它写得更好。你可以通过邮件联系通讯作者 Jacob Austin：jacobaustin123 [at] gmail [dot] com。你也可以在 [GitHub](https://github.com/jax-ml/scaling-book) 上提 issue、PR，或发起 discussion 来建议修改。
