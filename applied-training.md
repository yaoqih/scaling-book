---
layout: distill
title: "在 TPU 上训练 LLaMA 3"
# permalink: /main/
description: "我们用上一节学到的东西，来仔细推一遍：如果要在 TPU v5p 上训练 LLaMA 3，会怎么做？模型到底有多大？不同配置下训练成本差多少？该怎么分片？我们会做一些“手算级”的估算，把前面章节的结论落到真实模型上。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 6

previous_section_url: "../training"
previous_section_name: "第 5 部分：训练"

next_section_url: ../inference
next_section_name: "第 7 部分：推理"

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
  - name: "LLaMA 3 长什么样？"
  - name: "参数量与 FLOPs 怎么算"
  - name: "训练时如何分片 LLaMA 3-70B"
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

_本节目标是把上一节的结论用到一个非常实际的问题上：训练 LLaMA 3 这一“家族（herd）”模型。和前面不同，我们希望你自己多动手算。为此，我们把每个小问题的答案都折叠起来，方便你先自己试一遍。拿起笔手算一轮，会很有收获！_

### LLaMA 3 长什么样？

LLaMA-3 模型家族<d-cite key="llama3"></d-cite>主要包含 3 个模型：LLaMA 3 8B、70B 和 405B。我们主要聚焦 70B，把 8B 与 405B 留给你在最后的练习题里自行探索。下面是 LLaMA 3-70B 的架构参数，取自 LLaMA 的 [HuggingFace 页面](https://huggingface.co/meta-llama/Meta-Llama-3-70B/blob/main/config.json)。

| **超参**                    | **取值** |
| --------------------------- | --------- |
| $$n_\text{layers}$$ (L)     | 80        |
| $$d_\text{model}$$ (D)      | 8,192     |
| $$d_{ff}$$ (F)              | 28,672    |
| $$n_\text{heads}$$ (N)      | 64        |
| $$n_\text{kv_heads}$$ (K)   | 8         |
| $$d_\text{qkv}$$ (H)        | 128       |
| $$n_\text{embeddings}$$ (V) | 128,256   |

为了强调“这信息有多好找”，我们把 config 原文（以及对应关系）也贴在这里：

{% include figure.liquid path="assets/img/llama-json.png" class="img-fluid" %}

_把这些数字为很多开源 LLM 做成一张大表非常有用：你能很快横向对比不同模型的设计取舍。_

### 参数量与 FLOPs 怎么算

**问题：**只看这张表，你能算出 LLaMA 3-70B 的参数量吗？🤫 我们把[第 4 节](../transformers)的内容用起来，看看能不能算到 70B！

| 参数项           | 公式                                                                                                                                              | 数量                                                        |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| FFW 参数         | d_model * d_ff * 3（SwiGLU 的 gate/up/down 三个投影）* n_layers                                                                                                   | 8,192 * 8,192 * 3.5 * 3 * 80 = **56.3e9**                    |
| 词表参数         | 2（输入/输出 embedding）* n_embeddings * d_model                                                                                                | 2 * 128,256 * 8,192 = **2.1e9**                              |
| 注意力参数       | n_layers * [ 2（q 投影 + 拼接后的输出投影）* d_model * n_heads * d_qkv + 2（k 和 v）* d_model * n_kv_heads * d_qkv]                           | 80 * (2 * 8,192 * 64 * 128 + 2 * 8,192 * 8 * 128) = **12e9** |
|                  |                                                                                                                                                   | 56.3e9 + 2.1e9 + 12e9 = **70.4e9**                           |

很好！我们得到了预期的数量。你也会发现：FFW（前馈/MLP）参数几乎统治了总参数量；注意力虽然没那么大，但也不算可以忽略。

<p markdown=1 class="takeaway">**要点：**MLP 块里的 3 张大权重矩阵，通常比 Transformer 里其他数组都大得多；所以当我们估算模型显存或 FLOPs 时，很多时候几乎可以先把其他参数忽略掉。对 LLaMA 3-70B 来说，这三张矩阵就占了 70B 参数里的 56B。</p>

接下来算 FLOPs！*请回忆[第 4 节](../transformers)里训练 FLOPs 的通用规则。*

**问题：**训练时，LLaMA-3 每个 token、每个 step 大约要做多少 FLOPs？_这能帮我们估算整次训练到底有多贵。_

{% details 想一想后点此查看答案 %}

**答案：**如[第 4 节](../transformers)所示，训练时每个 token 约做 $$6 \cdot \text{参数量}$$ 次 FLOPs，所以这里大约是 `6 * 70e9 = 4.2e11` FLOPs/token——每个 token 每个 step 差不多半个 TFLOP。若假设算力受限、并且 FLOPs 利用率完美，那么在单颗 TPU v5p 上时间大约是 `4.2e11 / 4.59E+14 = 1ms`。

{% enddetails %}

**问题：**LLaMA 3 训练了大约 15 万亿（15T）token，总 FLOPs 是多少？

{% details 想一想后点此查看答案 %}

**答案：**很简单：`4.2e11 * 15e12 = 6.3e24 FLOPs`，也就是 6.3 yottaFLOPs。这当然是个天文数字！如果只用一颗 TPU，要花 `6.3e24 / 4.59E+14 = 435 years`（435 年）——同样很离谱。

{% enddetails %}

**问题：**假设我们用一整套 TPU v5p pod（16×20×28 = 8960 颗芯片）来训练，并且 bfloat16 的 MFU 只有 40%（假设算力受限），训练要多久？

{% details 想一想后点此查看答案 %}

**答案：**每颗 TPU v5p 的峰值是 4.59e14 FLOPs/s。按 40% MFU 计算，时间约为 `T = 6.3e24 / (8960 * 4.59e14 * 0.4) = 3.8e6 seconds`。**大约 44 天！**如果我们真能做到 40% MFU，这是一个相当“合理”的训练时长。

{% enddetails %}

**问题：**LLaMA 3-70B 预训练时的 batch size 大约是 400 万（4M）token。要支持这个 batch size，最少需要多少 TPU？_你可以假设参数用 bfloat16、优化器状态用 float32，并且每层做 4 次梯度 checkpoint。_

{% details 想一想后点此查看答案 %}

**答案：**这道题本质是在问“显存够不够”，因为这是对可用算力的硬约束。训练时 HBM 主要花在三处：模型参数、优化器状态、梯度 checkpoint。若假设权重 bfloat16、优化器状态 float32，并采用一个 _非常_ 保守的 checkpoint 策略（每层 4 次），则：

| **参数**         | 2 * 70GB                 | ~140GB  |
| **优化器状态**   | 8 * 70GB                 | ~560GB  |
| **梯度检查点**   | 2 * 8192 * 4e6 * 4 * 80   | ~20.9TB |
| **总计**         |                          | ~21.6TB |

总计约 21.6TB。你会发现：即便 checkpoint 策略已经很保守，梯度 checkpoint 仍然把内存占用“统治”了。我们当然可以把每层 checkpoint 降到 1 次，或做 microbatching，但这个数量级是合理的。按这个估算，每颗 TPU v5p 有 96GB HBM，因此需要 `21.6e12 / 96e9 = 225` 颗 TPU。其实不算多！

*那为什么不就用这么点 TPU 呢？* 因为训练时间会变成 `44 days * 8960 / 225 = 1752 days`——差不多四年。**这就太久了。**但这也清楚地说明：我们使用大规模集群，更多是为了要额外的 FLOPs，而不是因为显存不够。

{% enddetails %}

**问题：**在同样假设下，如果我们用 8960 颗 TPU v5p，那么每颗芯片平均要用多少内存？

{% details 想一想后点此查看答案 %}

**答案：**总内存仍约 21.6TB，摊到每颗芯片是 2.4GB 左右，几乎可以忽略。即便 checkpoint 更激进，比如每层 12 个 checkpoint，也不过每颗 8GB。以这种规模训练时，我们离“显存受限”还非常远。

{% enddetails %}

<p markdown=1 class="takeaway">**要点：**从“能不能跑”的角度，哪怕很大的模型也可以在很小的集群上训练；只是往往会非常慢。只要能算出一次训练的总 FLOPs，再假设一个保守的 MFU、并给定拓扑规模，我们就能把训练时长估个八九不离十。</p>

### 训练时如何分片 LLaMA 3-70B

延续上面的设定：我们要在 8960 芯 TPU v5p pod 上，用 4M token 的 batch size（每个 batch 是 1024 条长度 4096 的序列）训练 LLaMA 3-70B。下面我们来讨论：对这个模型来说，最好的分片策略是什么。

**问题：**在上述假设下，我们能只用 FSDP（Fully Sharded Data Parallel，全分片数据并行）训练吗？先假设我们完全不做序列/上下文并行。_这应该是你想到的第一个方案：简单，而且如果能成立，就不会引入额外通信。_

{% details 想一想后点此查看答案 %}

**答案：**这个答案会有点“抠字眼”。如上所述，LLaMA 3-70B 预训练序列长度是 4K，因此 4M token 的 batch 对应的*序列 batch size* 是 1024。也就是说，如果你坚持“纯数据并行/FSDP”，最多只能扩到 1024 颗芯片——_因为你只有 1024 条序列可用来做数据并行_。所以按“完全数据并行、且不引入额外通信”的朴素意义，答案是：不行。下一题会回答一个没那么抠的版本。

{% enddetails %}

**问题：**我们放宽“不能切序列”的要求。如果允许在 batch *和* 序列轴上一起做 FSDP（也就是序列/上下文并行也算进来），那能不能只靠 FSDP 在 8960 芯片上训练 LLaMA 3-70B？

{% details 想一想后点此查看答案 %}

**答案：**一旦允许做序列/上下文并行，我们确实能扩得更大。先算每设备 batch size：做 8960-way 的 FSDP 后，每颗 TPU 的 batch 大约是 `4 * 1024 * 1024 / 8960 = 468 tokens`。我们在上一节推过：当 $$\text{per device batch size} < 2550 / M_X$$ 时，FSDP 会变成 ICI 受限。由于这里是完整 3D pod，我们最多可以拿出 3 个轴，因此下界大约是 850；而我们远低于它。**所以答案仍然是不行：即便用满 3 个轴，也会稳稳地通信受限。**

{% enddetails %}

**问题：**那我们考虑“张量并行 + FSDP”的组合。是否存在某种搭配能让我们仍然保持算力受限？如果存在，FSDP 和张量并行分别做多少合适？

{% details 想一想后点此查看答案 %}

**答案：**先看“能不能跑得下”：我们知道，当每芯片 batch size 小于 $2550^2 / 2F = 113$ 时，会变成通信受限。上面算过我们略高于这个值——很好，至少还有机会！接下来选最优 FSDP 规模，可以用公式：

$$X_{opt} = \sqrt{\frac{2BN}{F}} = \sqrt{\frac{2 \cdot 4.19e6 \cdot 8960}{28672}} = 1618$$

把它四舍五入到一个更合理的 2 的倍数，大约是 2048-way FSDP + 4-way 张量并行。这个组合应该表现不错！

{% enddetails %}

<p markdown=1 class="takeaway">**要点：**用 4M token 的 batch，在完整 TPU v5p pod 上训练 LLaMA-3 时，我们可以把并行方式混起来：数据并行（1024-way）、序列并行（2-way）、张量并行（4-way），并且不至于通信受限；但如果尝试纯 FSDP 或 “FSDP + 序列并行”，就会通信受限。上一节推出来的那些公式确实非常实用。</p>

## 练习题

**问题 1（把 LLaMA 70B 扩到更多芯片）：**假设我们要用 4 个 pod、并保持同样的 batch size 来训练 LLaMA 3-70B。你会选什么并行方案？会算力受限还是通信受限？大概需要训练多久？*注意选对屋顶线的界。*

**问题 2（LLaMA 405B）：**

(a) 使用 LLaMA 3-405B 的 [config](https://huggingface.co/meta-llama/Llama-3.1-405B/blob/main/config.json)，像上面一样列出关键超参表。这个模型总参数量是多少？每个训练 step 做多少 FLOPs？如果训练 15T token，总 FLOPs 是多少？

(b) 假设我们用 8 个 TPU v5p pod 训练。你会选什么并行方案？训练大概多久？会算力受限还是通信受限？

<h3 markdown=1 class="next-section">第 6 节到这里结束。第 7 节（Transformer 推理）请点 [这里](../inference)。</h3>
