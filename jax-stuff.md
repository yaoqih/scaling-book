---
layout: distill
title: "JAX 上的 TPU 编程"
# permalink: /main/
description: "如何用 JAX 高效地把 TPU 跑满！本节大量内容改写自 <a href='https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html'>这篇</a>。你也可以在 <a href='https://colab.sandbox.google.com/'>Google Colab</a> 上用免费的 TPU 跑一跑文中的代码示例。"
date: 2025-02-04
future: true
htmlwidgets: true
hidden: false

section_number: 10

previous_section_url: "../profiling"
previous_section_name: "第 9 部分：性能分析"

next_section_url: ../conclusion
next_section_name: "第 11 部分：结语与延伸阅读"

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
  - name: Yash Katariya
    url: https://x.com/yashk2810
  - name: Reiner Pope<sup>*</sup>
    url: https://x.com/reinerpope

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: "JAX 里的并行是怎么运作的？"
    id: how-does-parallelism-work-in-jax
  - subsections:
    - name: "自动分片模式"
      id: auto-sharding-mode
    - name: "显式分片模式"
      id: explicit-sharding-mode
    - name: "手动分片模式：shard_map"
      id: manual-sharding-mode-via-shard_map
  - name: "练习题"
    id: worked-problems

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

## JAX 里的并行是怎么运作的？ {#how-does-parallelism-work-in-jax}

在多设备并行编程这件事上，JAX 大致提供了三套思路：

1. **编译器你来开！** 让 XLA 编译器自动把数组分片，并自动决定需要加什么通信才能让程序跑起来。这样你可以把一个单设备程序，几乎不改代码就扩到成千上万颗芯片上。
2. **JAX 你来开！** 自动并行很爽，但编译器偶尔也会“整活”。显式分片让你照常写单设备代码，但由 JAX 来负责分片传播（而不是编译器）。这样，当你的意图不明确时，JAX 可以直接问你：你到底想要什么？
3. **别替我猜，让我明写！** 编译器很强，但有时它会加你不想要的通信。某些场景下我们就想把通信写死：我只执行这些，不多也不少。

| 模式 | 视角 | 显式分片？ | 显式集合通信？ |
|:---:|:---:|:---:|:---:|
| Auto | 全局 | ❌ | ❌ |
| Explicit | 全局 | ✅ | ❌ |
| Manual | 每设备 | ✅ | ✅ |

对应地，JAX 也为这三种模式各提供了一套 API：

1. `jax.jit`（mesh 轴是 `Auto`）允许你把任何现有的 JAX 函数直接拿来，用分片输入去调用。JAX 会走 XLA 的 [Shardy](https://openxla.org/shardy) 编译器，自动并行化你的程序。需要时，XLA 会替你插入通信（AllGather、ReduceScatter、AllReduce 等），让现有算子在多芯片上仍保持原语义。它并不完美，但大多数情况下确实能让你在不改代码的情况下，把程序扩到任意规模。
2. `jax.jit`（mesh 轴是 `Explicit`）看起来跟 (1) 很像，但它把“分片传播”从 XLA 拉回到了 JAX 层：数组的 sharding 成了 JAX 类型系统的一部分。于是，当 JAX 检测到“这里该怎么通信”不明确时，它会在 trace 时直接报错，让用户补足信息。
3. `jax.shard_map` 更偏手工：你看到的是每个设备的局部视图，想通信就得自己写。比如：有个分片数组，但你想每个设备都拿到全集？加个 `jax.lax.all_gather`。想跨设备求和？加个 `jax.lax.psum`（AllReduce）。写起来更费劲，但更不容易发生“编译器替你做了你不想要的事”。

### 自动分片模式 {#auto-sharding-mode}

`jax.jit` 在 JAX 里其实扮演两个角色。顾名思义，它会把 Python 函数“即时编译”（通过 XLA/HLO/LLO）成可执行字节码，让它跑得更快。另一方面，如果输入已经分片，或者你指定了 `in_sharding` / `out_sharding`，它也会让 XLA 把计算分配到多设备上，并在需要时自动加通信。举个例子，下面是一个用 `jax.jit` 写“分片矩阵乘”的方式：

```py
import jax
import jax.numpy as jnp

# 运行在 TPU v5e 4x2 上：给硬件的两条物理轴起名。
mesh = jax.make_mesh(axis_shapes=(4, 2), axis_names=('X', 'Y'))

# 告诉 JAX：后续操作都在这张 mesh 上跑，这样你只要写 PartitionSpec P 即可。
jax.set_mesh(mesh)

# 创建权重矩阵 W 和输入激活 In，并按指定方式分片到设备上。
In = jnp.zeros((8, 2048), dtype=jnp.bfloat16, device=jax.NamedSharding(mesh, jax.P('X', 'Y')))
W = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, device=jax.NamedSharding(mesh, jax.P('Y', None)))

def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W)

# 显式编译这个分片 matmul。它会插入必要的通信（比如 matmul 后面的 AllReduce）。
jit_matmul = jax.jit(matmul_square, out_shardings=jax.P('X', None)).lower(In, W).compile()

out = jit_matmul(In, W)
```

这段代码会自动按照给定的分片把计算铺到多设备上。**但在硬件层面，它到底做了什么？**

1. 首先我们创建了分片好的 In 和 W。<d-footnote>注意我们这里怎么做的：这是创建“带指定分片”的数组的一种办法（在创建函数里传 `device`）。另一种是先用 `jnp.array(...)` 正常创建数组，然后再 `jax.device_put(..., jax.P('x', 'y'))`。还有一种是写一个“创建数组”的函数，然后 `jax.jit` 编译它，并在 `out_shardings` 里声明你想要的布局。</d-footnote>其中 W 沿缩并维度（contracting dimension）做 2 路分片，而 In 做了 4 路分片（同时沿缩并维度和输出维度）。这对应于 W[D<sub>Y</sub>, F] 与 In[B<sub>X</sub>, D<sub>Y</sub>] 的分片方式，也就是一种“模型并行 + 数据并行”的混合。
2. 如果在单设备上跑，`matmul_square` 只会把输入平方一下，然后做一次普通 matmul。但因为我们指定了 `out_shardings=P('X', None)`，输出会沿 batch 维分片、沿模型维复制；为了把不同 shard 的部分和加起来，就需要一次 AllReduce。

沿用前面章节的记号，这大致等价于：

1. Out[B<sub>X</sub>, F] { U<sub>Y</sub> } = In[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F]
2. Out[B<sub>X</sub>, F] = **AllReduce**(Out[B<sub>X</sub>, F] { U<sub>Y</sub> })

`jax.jit` 会自动替你加上这一步！你甚至可以用 `jit_matmul.as_text()` 打印 HLO，看它到底生成了什么（这里做了大量省略）：

```py
# 这个 fusion 就是分片输入与权重的实际 matmul
%fusion = bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} fusion(bf16[2,1024]{1,0:T(4,128)(2,1)} %param, bf16[8192,1024]{1,0:T(8,128)(2,1)S(1)} %copy-done)

# 把各设备上的部分和做规约
ROOT %AllReduce = bf16[2,8192]{1,0:T(4,128)(2,1)} AllReduce(bf16[2,8192]{1,0:T(4,128)(2,1)S(1)} %fusion)
```

你能在上面同时看到 matmul（fusion）与 AllReduce。尤其注意形状：`bf16[2, 1024]` 是激活的“局部视图”。因为 `batch_size=8` 被分到 4 个设备上，同时 `d_model=2048` 也被拆成了 2 份。

**这确实有点像魔法。** 无论你的程序多复杂，[Shardy](https://openxla.org/shardy) + `jit` 都会尽量为所有中间激活推导出合适的分片，并在必要时插入通信。当然，Shardy 也会翻车：你可能 profile 一眼就发现不对——某个巨大的 AllGather 占了 80% 的时间，但明明不需要。遇到这种情况，你可以用 `jax.lax.with_sharding_constraint` 给某些中间张量强行“定调”。比如下面这个例子（不一定是个好主意）展示了如何把两次 matmul 中间的激活强制沿 `y` 维分片：

```py
import jax
import jax.numpy as jnp

mesh = jax.make_mesh((4, 2), ('X', 'Y'))

def matmul(x, Win, Wout):
  hidden = jnp.einsum('bd,df->bf', x, Win)
  hidden = jax.lax.with_sharding_constraint(hidden, jax.P('X', 'Y'))
  return jnp.einsum('bf,df->bd', hidden, Wout)
```

在“自动分片”那套世界观里，你会花相当多的时间用 `jax.lax.with_sharding_constraint` 来调中间张量的布局。但这种“挠编译器痒痒”的编程体验公认很折磨：你可以给每个中间变量都标注一遍，还是不确定最终结果是否符合预期。那换个角度：如果让 JAX 自己来做分片传播、并让它能更严格地要求“你把话说清楚”呢？

### 显式分片模式 {#explicit-sharding-mode}

显式分片（也叫“类型里带分片”，sharding in types）看起来和自动分片很像，但关键区别是：分片传播发生在 JAX 层，而不是 XLA 里！JAX 的每个算子都有一条 sharding 规则：给定输入的 sharding，推导输出应该怎么分片。你可以用 `jax.typeof` 在 trace 时看到推导结果：

```py
import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np

# 运行在 TPU v5e 2x2 上：给硬件的两条物理轴起名。
mesh = jax.make_mesh(axis_shapes=(2, 2), axis_names=('X', 'Y'),
                                       axis_types=(shd.AxisType.Explicit, shd.AxisType.Explicit))

# 告诉 JAX：后续操作都在这张 mesh 上跑，这样你只要写 PartitionSpec P 即可。
jax.set_mesh(mesh)

x = jax.device_put(np.arange(16).reshape(8, 2), jax.P('X', 'Y'))

@jax.jit
def f(x):
  print(jax.typeof(x))  # bfloat16[8@X,2@Y]
  out = x * 2
  print(jax.typeof(out))  # bfloat16[8@X,2@Y]
  return out

f(x)
```

你可以看到：JAX 把输入 `x` 的 sharding 传播到了输出 `out` 上，而且我们可以用 `jax.typeof` 在 trace 时把它打印出来。对大多数算子来说，这些规则都很直观，因为“合理选择”基本只有一个（比如逐元素算子通常就沿用输入的分片）。但也有一些算子会出现歧义：输出到底该怎么分？这时 JAX 会在 trace 时直接抛错，让程序员显式提供 `out_sharding`（比如 `jnp.einsum`、`jnp.reshape` 等）。下面是一个会发生冲突的例子：

```py
# 创建权重矩阵 W 和输入激活 In，并按指定方式分片到设备上。
In = jnp.zeros((8, 2048), dtype=jnp.bfloat16, out_sharding=jax.P('X', 'Y'))
W = jnp.zeros((2048, 8192), dtype=jnp.bfloat16, out_sharding=jax.P('Y', None))

@jax.jit
def matmul_square(In, W):
  print(jax.typeof(In))  # bfloat16[8@X, 2048@Y]
  print(jax.typeof(W))  # bfloat16[2048@Y, 8192]
  return jnp.einsum('bd,df->bf', jnp.square(In), W)

matmul_square(In, W)  # 这里会报错
```

这段代码会报：`Contracting dimensions are sharded and it is ambiguous how the output should be sharded. Please specify the output sharding via the `out_sharding` parameter. Got lhs_contracting_spec=('Y',) and rhs_contracting_spec=('Y',)`

这很棒，因为 einsum 的输出 sharding 的确是有歧义的。比如输出可以是：
* P('X', 'Y')，会诱发一次 reduce-scatter；或者
* P('X', None)，会诱发一次 all-reduce。

和 Auto 模式不同，Explicit 模式一旦检测到“通信语义不明确”，就会直接报错让你来拍板。于是你可以这样写：

```py
@jax.jit
def matmul_square(In, W):
  return jnp.einsum('bd,df->bf', jnp.square(In), W, out_sharding=jax.P('X', 'Y'))

out = matmul_square(In, W)
print(jax.typeof(out))  # bfloat16[8@X,8192@Y]
```

Auto 模式与 Explicit 模式还可以通过 `jax.sharding.auto_axes` 与 `jax.sharding.explicit_axes` 组合使用。更详细的说明可以看这份很不错的文档：[explicit sharding](https://docs.jax.dev/en/latest/notebooks/explicit-sharding.html)。

### 手动分片模式：shard_map {#manual-sharding-mode-via-shard_map}

如果说 Shardy 是“编译器你来开”的模式，那 JAX 的 [shard_map](https://jax.readthedocs.io/en/latest/jep/14273-shard-map.html) 就是把方向盘完全交回你手里：你和 `jax.jit` 一样要指定输入如何分片，但随后所有通信都需要你显式写出来。`jax.jit` 给你的是跨设备的全局视角，而 `shard_map` 给你的是“每设备视角”的局部程序。

看个例子。先别跑，试着想想这个函数到底做了什么：<d-footnote>如果你想在 Colab 里自己玩（用 CPU 模拟 mesh），可以用这个 cell：`import jax; jax.config.update('jax_num_cpu_devices', 8)`。</d-footnote>

```py
import jax
import jax.numpy as jnp
import jax.sharding as shd

mesh = jax.make_mesh((2, 4), ('x', 'y'), (shd.AxisType.Explicit, shd.AxisType.Explicit))
jax.set_mesh(mesh)

x = jnp.arange(0, 512, dtype=jnp.int32, out_sharding=jax.P(('x', 'y')))

# 这个函数每次只会在数组的 1/8 上运行。
@jax.shard_map(in_specs=jax.P(('x', 'y')), out_specs=jax.P())
def slice_and_average(x):
  assert x.shape == (512 // 8,)
  return jax.lax.pmean(x[:4], axis_name=('x', 'y'))

out = slice_and_average(x)
assert out.shape == (4,)
```

**它做了什么？** `slice_and_average` 在每颗 TPU 上都会运行一次，但每颗 TPU 只看到数组的 1/8。它会取这 1/8 里的前 4 个元素，然后把它们在整个 mesh 上做平均。也就是说，我们等价在做：`mean(x[:4], x[64:68], x[128:132], …)`。挺酷的，因为这在 JAX 里并不是很好表达的一类操作。

**为什么不直接用 `jax.jit`？** 如果用 `jax.jit`，`slice_and_average` 看到的是数组的全局视角（完整的 `[512,]`）。你得先切出一段“非均匀”的子切片，再做平均；XLA 还得自己理解你到底想要什么通信。它可能会加错通信，或者直接懵掉。在 `shard_map` 下，我们看到的是局部视图，只写我们需要的那一点点通信。

**例子（collective matmul）：** 再来一个更贴近真实系统的例子：假设我们要做模型并行，激活一开始是按模型维分片的，也就是 A[B<sub>X</sub>, D<sub>Y</sub>] \* W[D, F<sub>Y</sub>] -> Out[B<sub>X</sub>, F<sub>Y</sub>]。朴素做法是先把 A 做 AllGather，然后再做一次本地矩阵乘：

1. A[B<sub>X</sub>, D] = **AllGather**<sub>Y</sub>(A[B<sub>X</sub>, D<sub>Y</sub>])
2. Out[B<sub>X</sub>, F<sub>Y</sub>] = A[B<sub>X</sub>, D] *<sub>D</sub> W[D, F<sub>Y</sub>]

但这很糟，因为它没法把通信和计算重叠起来。而重叠通信与计算的典型方法叫 **collective matmul**，在 [Wang 等人 2023](https://dl.acm.org/doi/pdf/10.1145/3567955.3567959) 里有介绍。算法大意是：

* 对每个 Y shard：用 A 的本地块与 W 的本地块做一次 matmul，得到形状 `[B / X, F / Y]` 的部分结果；同时，循环地置换（permute）A，让下一块数据来到本地，再做一次 matmul，把结果累加起来。

用 `jax.shard_map` 实现起来很直接：

```py
import functools

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np

# 这段代码假设跑在 TPU v5e-8 上。如果你拿不到这个环境，
# 可以尝试设置：jax.config.update('jax_num_cpu_devices', 8)。
#
mesh = jax.make_mesh(axis_shapes=(2, 4), axis_names=('X', 'Y'),
                                       axis_types=(shd.AxisType.Explicit, shd.AxisType.Explicit))
jax.set_mesh(mesh)

B, D, F = 1024, 2048, 8192
A = jnp.arange(np.prod((B, D))).reshape((B, D))
W = jnp.arange(np.prod((D, F))).reshape((D, F))

A = jax.device_put(A, jax.P('X', 'Y'))
W = jax.device_put(W, jax.P(None, 'Y'))

@functools.partial(jax.jit, out_shardings=jax.P('X', 'Y'))
def matmul(lhs, rhs):
  return lhs @ rhs

def collective_matmul_allgather_lhs_contracting(lhs, rhs):
  # lhs 是循环移动的那个 operand；rhs 是本地块
  axis_size = jax.lax.axis_size('Y')  # 这个例子里 axis_size = 4
  idx = jax.lax.axis_index('Y')

  chunk_size = lhs.shape[1]
  assert rhs.shape[0] % chunk_size == 0

  def f(i, carrys):
    accum, lhs = carrys
    rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, (idx + i) % axis_size * chunk_size, chunk_size)
    # 对一个 chunk 做 matmul
    update = lhs @ rhs_chunk
    # 循环左移（circular shift）
    lhs = jax.lax.ppermute(
        lhs,
        axis_name='Y',
        perm=[(j, (j - 1) % axis_size) for j in range(axis_size)]
    )
    return accum + update, lhs

  accum = jnp.zeros((lhs.shape[0], rhs.shape[1]), dtype=lhs.dtype)
  accum = jax.lax.pvary(accum, ('X', 'Y'))
  accum, lhs = jax.lax.fori_loop(0, axis_size - 1, f, (accum, lhs), unroll=True)

  # 最后一个 chunk：在最终 permute 之后再算，保证 lhs 回到初始状态
  i = axis_size - 1
  rhs_chunk = jax.lax.dynamic_slice_in_dim(rhs, (idx + i) % axis_size * chunk_size, chunk_size)
  update = lhs @ rhs_chunk
  return accum + update

jit_sharded_f = jax.jit(jax.shard_map(
  collective_matmul_allgather_lhs_contracting,
  in_specs=(jax.P('X', 'Y'), jax.P(None, 'Y')), out_specs=jax.P('X', 'Y')))

shmapped_out = jit_sharded_f(A, W)
expected_out = matmul(A, W)

np.testing.assert_array_equal(shmapped_out, expected_out)
```

挺漂亮对吧？我们甚至可以 bench 一下，会发现它真的快了很多！这是默认的 `jax.jit` matmul profile：它要 311us，并且一开始有个很大的阻塞式 AllGather：([链接](https://imgur.com/a/e9I6SrM))

{% include figure.liquid path="assets/img/not-overlapped.png" class="img-fluid" %}

而上面这个实现是 244us（[链接](https://imgur.com/a/21iy0Sv)）。你会发现 profile 里几乎看不到 AllGather 了：全是有用工作！FLOPs 利用率也更高。

{% include figure.liquid path="assets/img/overlapped.png" class="img-fluid" %}

顺带一提：如果缩并维度完全不分片，matmul 时间大约是 [224us](https://imgur.com/a/i3gNKfq)。也就是说，我们已经非常接近“不分片基线”了。这就是你在实际项目里可能会做的一类性能工程：为了把 TPU 利用率拉满，手工把通信和计算重叠起来。更多 `shard_map` 的例子也可以看这篇：[shard_map notebook](https://jax.readthedocs.io/en/latest/notebooks/shard_map.html#example-1-all-gather-on-one-side)。

下面给几道很实用的练习题，你可以尝试用 `jax.jit` 或 `shard_map` 把它们实现出来！

## 练习题 {#worked-problems}

下面是一些和 JAX 并行相关的“杂题”。之后我可能会再补几道。做这些题你需要在 Colab 上有一些 TPU（比如可以用公共的 TPUv2-8）。从这里开始，我们假设你有 N 个设备可用。

**题目 1：** 令 **A** 是一个激活数组，形状为 float32[S<sub>X</sub>, D<sub>Y</sub>]，并且 `X * Y = N`。请做：

1. 用 JAX 写一个函数，计算每个 `(X, Y)` shard 内部的平均值：返回一个 `[X, Y]` 的数组，其中 `arr[i, j]` 是 shard `(i, j)` 的平均。分别用 `jax.jit` 和 `shard_map` 做一次，并 profile 看各自耗时。有没有出现通信？*提示：理论上不该有，但 XLA 有时会自己加。*

2. 用 JAX 写一个函数，在每个 shard X 内计算 `roll(x, shift, axis=0) - x`（shift 自己任选）。我没那么狠，不要求你用 `jax.jit` 写这个；直接用 `shard_map` 即可。

{% details 点此查看答案 %}

**第 1 问：** 下面是一个参考解。注意 `jax.jit` 的实现里需要做不少 reshape。

```py
import numpy as np

import jax
import jax.numpy as jnp

mesh = jax.make_mesh((4, 2), ('X','Y'))

average_shmap = jax.shard_map(
    lambda x: x.mean(keepdims=True),
    mesh=mesh,
    in_specs=jax.P('X','Y'), out_specs=jax.P('X','Y')
)

def average(x):
  X, Y = mesh.axis_sizes
  return x.reshape(X, x.shape[0] // X, Y, x.shape[1] // Y).mean(axis=(1, 3))

average_jit = jax.jit(average, out_shardings=jax.NamedSharding(mesh, jax.P('X','Y')))

x = jnp.arange(8 * 64 * 8, dtype=jnp.int32).reshape(8 * 64, 8)
x = jax.device_put(x, jax.NamedSharding(mesh, jax.P('X','Y')))

y1 = average_shmap(x)
y2 = average_jit(x)

np.testing.assert_array_equal(y1, y2)
```

**第 2 问：** 下面是一个类似的参考解。

```py
import numpy as np

import jax
import jax.numpy as jnp

import functools

P = jax.sharding.PartitionSpec

mesh = jax.make_mesh((4, 2), ('X','Y'))

def shift_shmap(x, shift: int):
  shmapped = jax.shard_map(
      lambda x: jnp.roll(x, shift, axis=0),
      mesh=mesh,
      in_specs=jax.P('X','Y'), out_specs=jax.P('X','Y')
  )
  return shmapped(x)

@functools.partial(jax.jit, static_argnames=['shift'], out_shardings=jax.NamedSharding(mesh, jax.P('X','Y')))
def shift_jit(x, shift: int):
  X, Y = mesh.axis_sizes
  reshaped = x.reshape(X, x.shape[0] // X, -1)
  return jnp.roll(reshaped, shift, axis=1).reshape(x.shape[0], x.shape[1])

x = jnp.arange(8 * 64 * 8, dtype=jnp.int32).reshape(8 * 64, 8)
x = jax.device_put(x, jax.NamedSharding(mesh, jax.P('X','Y')))

y1 = shift_shmap(x, 5)
y2 = shift_jit(x, 5)

np.testing.assert_array_equal(y1, y2)
```

{% enddetails %}

**题目 2：** 下面我们来一起做一个简化版的 Mixture-of-Experts（MoE）。令 **W**: float32[E<sub>X</sub>, D, F] 是一组 E 个“专家矩阵”。令 **A**: float32[S<sub>X</sub>, D] 是激活；令 **B**: int32[S<sub>X</sub>] 是路由分配，其中 B[i] 是 `[0, E)` 的整数，表示第 i 个 token 应该走哪个专家。我们希望写一个函数：`Out[i] = W[B[i]] @ A[i]`。

1. 先忽略分片：把所有张量设到单卡能装下，实现一个本地版本。*注意不要 materialize 出形状 `[S, D, F]` 的大数组！提示：可以把 token 按专家分组，写到一个形状 `[E, S, D]` 的新 buffer 里，并注意 mask（为什么第二维需要是 S？）。*

2. 直接对 (1) 用 `jax.jit` 编译会发生一些事情。profile 一下：它决定加了什么通信？跑了多久？

3. 你会发现一个问题：它很可能会把所有激活 **A** 先 gather 到本地，也就是 AllGather<sub>X</sub>([S<sub>X</sub>, D])。这不仅通信开销大，而且如果本地装不下完整激活，内存上也顶不住。请用 `shard_map` + 显式通信来实现：

      1. 第一版可以先用 `jax.lax.all_gather`，然后像 (1) 那样 reorder。

      2. 第二版尽量避免 materialize 任何 `[E, S, D]` 的数组：尝试在 `jax.lax.while_loop` 里配合 `jax.lax.all_to_all` 做“ragged”计算。这样你可以避免把 padding 算一遍，也避免把完整激活攒出来。相比第一版能快多少？

4. 真实 MoE 通常会把一个 token 路由到多个（k）专家，然后对结果做平均。把上面改成这种情况：令 **B**: int32[S, k]。

{% details 点此查看（部分）答案 %}

**第 1/2 问：** 做法很多。下面给一个“按专家循环 + mask”的简单方案：

```py
def moe_local(W: jnp.ndarray, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
    S, _ = A.shape
    E, _, F = W.shape

    def expert_forward(carry, e):
        output = carry  # [S, F]
        mask = (B == e)[:, None]  # [S, 1]
        expert_result = A @ W[e]  # [S, F] - this expert's transform of ALL tokens
        output = output + expert_result * mask  # Only keep results for assigned tokens
        return output, None

    output = jnp.zeros((S, F))
    output, _ = lax.scan(expert_forward, output, jnp.arange(E))

    return output
```

你也可以用 `jax.lax.ragged_dot`，它会做类似的事情，但通常更高效。

**第 3 问：** 这里只给一个伪代码级的思路（如果你有更干净的实现，欢迎补充）：

```py
chunk_size = 128
def matmul(W, x, B):
  i = 0
  x = # sort x according to assignments
  while (chunk := x[i:i+chunk_size].any()):
     chunk = all_to_all(chunk)
     out = matmul_local(W, chunk)
  return concat(out)
```

核心思路是：对数组分块（chunk），先按路由把它们 sort/pack，再做 all_to_all，然后做本地 FLOPs。

{% enddetails %}

**题目 3：** 上面的 collective matmul 其实和真实 LLM 很相关。我们把例子改到“完整 Transformer 栈”的方向：

1. 先实现一个 AllReduce 的 collective matmul：A[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W[D<sub>Y</sub>, F] -> Out[B<sub>X</sub>, F]。注意输出并没有被复制。朴素算法上面已经讲过：本地 matmul + AllReduce。请尝试实现一个“通信与计算重叠”的 collective 版本。*提示：可以沿输出维做 tile，并用 `jax.lax.psum`（也就是 AllReduce）。* *备注：受 XLA 的实现方式影响，它可能不会比基线更快。*

2. 上面那个 AllReduce 版本的对偶（complement）是 ReduceScatter collective matmul：Tmp[B<sub>X</sub>, F<sub>Y</sub>] \*<sub>F</sub> W2[F<sub>Y</sub>, D] -> Out[B<sub>X</sub>, D<sub>Y</sub>]。它出现在 Transformer 的 down-projection 矩阵里。请用 JAX 实现一个通信与计算重叠的版本，并注意只传输你必须传的最小数据量。*提示：可以在累加结果时 permute。*

3. 把这两个拼起来，实现一个端到端的 Transformer block：In[B<sub>X</sub>, D<sub>Y</sub>] \*<sub>D</sub> W<sub>in</sub>[D, F<sub>Y</sub>] \*<sub>F</sub> W<sub>out</sub>[F<sub>Y</sub>, D] -> Out[B<sub>X</sub>, D<sub>Y</sub>]，并让通信与计算重叠。<d-footnote>同前：因为这里省略了非线性，你不能先算 $W_{in} \cdot W_{out}$。</d-footnote> 它比 `jax.jit` 的实现快多少？

**题目 4：** 上面这些 collective matmul 都是单向的：只朝一个方向 permute。请把 AllReduce collective matmul 和 ReduceScatter collective matmul 都改成双向通信。能快多少？

### 第 10 部分到此为止。如果想看最后的总结与延伸阅读，点[这里](../conclusion)。
