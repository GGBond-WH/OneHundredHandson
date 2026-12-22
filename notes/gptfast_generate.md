# Day 40 · gpt-fast 的生成流程

**为什么 Decode 时不用拼接历史 KV？** 模型在生成前为每层 Attention 预分配了缓存。历史 K/V 已经在里面，当前输入的 K/V 算出来后，按 `input_pos` 写到对应位置即可。

## 1. 四个函数如何配合

普通生成路径中，假设要生成 N 个新 token（N ≥ 1）。

```text
generate                    准备缓存和输出序列，安排生成步骤
├── prefill                 处理整个 prompt，采样第一个新 token
└── decode_n_tokens         循环 N - 1 次，每步更新当前 token 和位置
    └── decode_one_token    处理一个 token，采样下一个 token
```

第一个新 token 已经由 Prefill 采样得到，所以 `generate` 把剩余的 `max_new_tokens - 1` 步交给 `decode_n_tokens`。单步函数只负责一次推理和采样。[生成入口](https://github.com/meta-pytorch/gpt-fast/blob/main/generate.py#L139-L203)

## 2. input_pos 如何变化

`input_pos` 记录**本次送入模型的 token 的绝对位置**。假设 prompt 是 ABC，接下来要生成 DEF。

| 阶段 | 本次输入 | input_pos | 本步写完后缓存覆盖的 token | 采样结果 |
|---|---|---|---|---|
| Prefill | ABC | `[0, 1, 2]` | ABC | D |
| Decode 1 | D | `[3]` | ABCD | E |
| Decode 2 | E | `[4]` | ABCDE | F |

Prefill 用 `torch.arange(0, T)` 生成位置下标。第一步 Decode 从 `[T]` 开始，之后每步执行 `input_pos += 1`。模型用这些下标选取 RoPE 所需的旋转频率、确定 K/V 写入位置，并调整因果 mask 的位置偏移。

表里最后一次采样得到 F 时，输出序列已经是 ABCDEF，缓存只覆盖 ABCDE。只有把 F 再送进模型，才会算出它的 K/V。

## 3. Prefill 和 Decode 的调用差异

| 普通批量生成 | Prefill | 单步 Decode |
|---|---|---|
| 模型输入 | 整段 prompt，`[B, T]` | 每个样本一个 token，`[B, 1]` |
| input_pos 形状 | `[T]` | `[1]` |
| 本次写入 | 每层写入 T 个位置 | 每层写入 1 个位置 |
| 采样依据 | prompt 最后一个位置的 logits | 当前唯一位置的 logits |

这条路径里，整个 batch 共享一组位置下标。Prefill 为整段输入构造因果 mask，Decode 从预先构造的 BlockMask 中选取当前 Query 对应的块。[四个函数中的单步与循环逻辑](https://github.com/meta-pytorch/gpt-fast/blob/main/generate.py#L58-L86)

## 4. 历史 KV 存在哪里

`model.setup_caches()` 为每层的 `attention.kv_cache` 准备 K、V 两个缓冲区。每次 forward 时，Attention 计算当前输入的 K/V，再调用缓存的 `update()`，沿序列维度写入 `input_pos` 指定的位置。这样历史数据可以留在原处，生成循环也无需逐层传回 `past_kv`。[缓存分配与写入](https://github.com/meta-pytorch/gpt-fast/blob/main/model.py#L88-L142) · [Attention 更新缓存](https://github.com/meta-pytorch/gpt-fast/blob/main/model.py#L185-L201)

`generate` 末尾的 `torch.cat(generated_tokens, dim=-1)` 拼接的是生成的 token ID，用于填充最终输出序列。这个操作与每层 K/V 的更新相互独立。

## 5. 与我的 Dynamic Cache 对比

我的实现沿 `dim=2` 拼接历史和当前 K/V，每一步都会复制历史数据。缓存张量的序列长度就是已处理的 token 数。gpt-fast 提前分配空间，张量的序列维度表示**容量**，当前有效范围由位置决定。

以处理 D 为例，当前 Query 的绝对位置是 3，静态缓存容量为 8。

```text
位置                0  1  2  3  4  5  6  7
Dynamic Cache      A  B  C  D
Static Cache       A  B  C  D  ·  ·  ·  ·
D 可见的位置        1  1  1  1  0  0  0  0
```

在没有 padding 的单 token Decode 中，我的动态缓存只含历史和当前 token，可以省略因果 mask。gpt-fast 的 Attention 使用整块静态缓存，需要屏蔽位置 4～7。即使空位全是零，分数 0 经过 softmax 仍会分走概率。

两种缓存都遵守同一条因果规则：**Query 只能看到绝对位置小于等于自己的 Key**。如果一次输入多个新 token，动态缓存也要防止靠前的 Query 看到本次输入中靠后的 token。
