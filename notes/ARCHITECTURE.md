# TinyGPT 架构说明

本模型是字符级的 decoder-only Transformer：输入一段字符的 token ID，为每个位置输出对下一个字符的预测分数。主体采用 Pre-LN Block，使用多头因果自注意力、可学习的位置嵌入，以及输入输出权重共享。

对应实现：[GPT / Block](../week04_gpt/model.py)、[LayerNorm / MLP](../week04_gpt/layers.py)、[CausalSelfAttention](../week03_attention/CausalSelfAttention.py)。训练与生成入口是 [train_tiny_gpt.py](../week04_gpt/train_tiny_gpt.py)。

## 1. 符号与输入约定

| 符号 | 含义 | 当前训练配置 |
|---|---|---|
| `B` | batch size | 32 |
| `T` | 本次输入的实际序列长度 | 训练时为 64，生成时可以更短 |
| `L` | 生成过程中累计保存的序列长度，可以大于 S | 从 prompt 的 14 增加到 314 |
| `S` | 最大上下文长度，即 `block_size` | 64 |
| `C` | 隐藏特征维度，即 `n_embd` | 128 |
| `V` | 词表大小，由 `tokenizer.vocab_size` 决定 | 当前语料得到 66 |
| `H` | attention 头数，即 `n_head` | 4 |
| `D` | 每个头的维度，`D = C / H` | 32 |
| `N` | Block 数量，即 `n_layers` | 4 |

输入 `idx` 是形状为 `[B,T]` 的整数张量，元素为范围 `[0,V)` 内的 token ID；可选的 `target` 也是 `[B,T]`。模型输入需要满足 `1 <= T <= S`，且 `C` 能被 `H` 整除。输入与模型参数位于同一设备。

`T` 是这次实际输入的长度，`S` 是模型支持的上限。例如，生成开头只有 14 个字符时，`T=14`，而 `S` 仍然是 64。

## 2. 整体数据流

```text
idx [B,T]                         positions 0..T-1 [T]
    |                                      |
    v                                      v
tok_emb                              pos_emb
weight [V,C]                         weight [S,C]
    |                                      |
    v                                      v
token_emb [B,T,C]                   position_emb [T,C]
    |                                      |
    +---------------- (+) <----------------+
                       |
                       v
                   x [B,T,C]
                       |
                       v
              Block 0 -> ... -> Block N-1
                       | [B,T,C]
                       v
                      ln_f
                       | [B,T,C]
                       v
                lm_head: C -> V
                       |
                       v
                logits [B,T,V]
```

`tok_emb` 根据字符 ID 查出对应的 C 维向量。`pos_emb` 根据位置编号 `0..T-1` 查出位置向量，其 `[T,C]` 输出沿 batch 维度广播，与 `[B,T,C]` 的 token 向量相加。

每个 Block 保持 `[B,T,C]` 的形状。不同 Block 是独立创建的实例，各自拥有 attention、MLP 和 LayerNorm 参数。最后经过一次独立的 `ln_f`，再由 `lm_head` 将最后一维从 `C` 投影到 `V`。

## 3. Pre-LN Block 与残差连接

一个 Block 包含两个子层，每个子层都先做 LayerNorm，再计算变换，最后与该子层的原输入相加：

`h = x + attn(ln1(x))`

`y = h + mlp(ln2(h))`

```text
x [B,T,C] ---------------------------+
    |                                |
    v                                |
   ln1                               |
    | [B,T,C]                        |
    v                                |
CausalSelfAttention                  |
    | [B,T,C]                        |
    v                                |
   (+) <-----------------------------+
    |
    v
h [B,T,C] ---------------------------+
    |                                |
    v                                |
   ln2                               |
    | [B,T,C]                        |
    v                                |
   MLP                               |
    | [B,T,C]                        |
    v                                |
   (+) <-----------------------------+
    |
    v
y [B,T,C]
```

两条右侧支路都直接传递各自子层的原输入，绕过 LayerNorm 和子层计算。残差加法由 `Block` 完成，attention 和 MLP 返回各自的变换结果。加法两侧形状相同，因此 Block 输入输出都为 `[B,T,C]`。

### LayerNorm

每个 token 独立沿最后一维 `C` 求均值与总体方差，统计量形状为 `[B,T,1]`，不跨 batch 或 token 位置计算统计量。

`LN(x) = gamma * (x - mean) / sqrt(var + 1e-5) + beta`

其中方差使用 `correction=0`，`gamma`、`beta` 的形状都是 `[C]`，通过广播作用于每个位置。归一化保持输入形状不变。`ln1`、`ln2` 和模型末尾的 `ln_f` 各自拥有独立参数。

## 4. 多头因果自注意力

Attention 负责让当前位置从它允许看到的位置获取信息。每个头使用 `D` 维特征计算自己的注意力，最后把所有头的结果拼接回 `C` 维。

| 步骤 | 操作或含义 | 张量形状 |
|---|---|---|
| 输入 | 已经过 `ln1` 的特征 | `[B,T,C]` |
| QKV 投影 | `Linear3C`，一次生成 Q、K、V | `[B,T,3C]` |
| 拆分 | 沿最后一维切成 Q、K、V | 各为 `[B,T,C]` |
| 分头 | 把 C 拆成 H 个 D 维头 | 各为 `[B,T,H,D]` |
| 调整维度 | 交换 T、H，便于逐头计算 | 各为 `[B,H,T,D]` |
| 注意力分数 | `Q @ K.transpose(-1,-2) / sqrt(D)` | `[B,H,T,T]` |
| 因果 mask | 把未来位置的分数填为负无穷 | `[B,H,T,T]` |
| softmax | 沿最后一维，也就是 key 的位置维度归一化 | `[B,H,T,T]` |
| attention dropout | 作用于归一化后的注意力权重 | `[B,H,T,T]` |
| 汇总 V | 注意力权重乘 V | `[B,H,T,D]` |
| 合并头 | 交换 H、T，连续化后合并 H、D | `[B,T,C]` |
| 输出投影 | `Linearend`，将所有头的信息重新组合 | `[B,T,C]` |
| residual dropout | 作用于输出投影的结果 | `[B,T,C]` |

注意力矩阵的行对应 query 位置，列对应 key 位置。位置 `i` 可以访问 `j <= i` 的位置，包括它自己；`j > i` 的严格上三角位置被屏蔽，softmax 后对应权重为 0。

因果 mask 以 `[S,S]` 的下三角 buffer `tril` 保存，每次前向使用其中的 `[T,T]` 部分，广播到所有 batch 和 attention 头。它随模型迁移设备，不参与梯度更新，也不计入参数量。

默认调用只返回 attention 输出。测试选项 `option_test=True` 还会返回 attention dropout 之后的 `wei`，形状为 `[B,H,T,T]`。

## 5. MLP 与 dropout

MLP 对每个位置的特征做非线性变换。它只处理最后一维 `C`，不会在不同 token 位置之间混合信息；上下文信息已经由前面的 attention 融入输入。所有 batch 样本和位置使用该 Block 中同一套 MLP 参数。

| 步骤 | 作用 | 输出形状 |
|---|---|---|
| 输入 | 已经过 `ln2` 的特征 | `[B,T,C]` |
| `Linear1` | 从 C 扩展到 4C | `[B,T,4C]` |
| GELU | 引入非线性 | `[B,T,4C]` |
| `Linear2` | 从 4C 投影回 C | `[B,T,C]` |
| dropout | 训练时随机丢弃部分输出 | `[B,T,C]` |

GELU 使两层线性投影之间具有非线性表达能力。恢复成 C 维后，MLP 的输出才能与原输入进行残差相加。

当前代码的 dropout 设置如下：

| 位置 | 当前概率 |
|---|---|
| attention softmax 后 | 0.0，Block 使用 attention 构造函数的默认值 |
| attention 输出投影后 | 0.0，同上 |
| MLP 输出投影后 | 0.5，来自 `nn.Dropout()` 的默认值 |

`model.train()` 时 dropout 生效，`model.eval()` 时 dropout 是恒等映射。两种模式都不会改变张量形状。

## 6. 权重共享、初始化与参数量

`tok_emb.weight` 与 `lm_head.weight` 引用同一个 Parameter `W`，形状为 `[V,C]`。输入端按 ID 查找 W 的行，输出端使用 `x @ W.T + bias` 计算 V 个字符的分数。

```text
                 W [V,C]
              one Parameter
               /         \
              v           v
      tok_emb lookup    lm_head projection
```

两条计算路径的梯度会累加到同一份权重。`lm_head.bias` 仍是独立的 `[V]` 参数，位置嵌入也保留独立的 `[S,C]` 权重。

当前初始化在 `GPT`、`MLP`、`CausalSelfAttention` 各自的构造函数中完成：

| 参数 | 初始化 |
|---|---|
| 所有 Linear、Embedding 的 weight | 均值 0、标准差 0.02 的正态分布 |
| 所有 Linear 的 bias | 全 0 |
| LayerNorm 的 gamma | 全 1 |
| LayerNorm 的 beta | 全 0 |

共享的 token embedding 权重通过 `lm_head.weight` 完成初始化。前向计算期间不重新初始化参数。

`count_params()` 累加所有独立 Parameter 的元素数量，共享权重只计一次，因果 mask 和中间激活不计入。按照当前保留所有 Linear bias 的结构，参数量为：

`P = N * (12*C*C + 13*C) + V*C + S*C + V + 2*C`

其中每个 Block 占 `12*C*C + 13*C`，其余依次为共享的字符嵌入、位置嵌入、输出 bias 和最终 LayerNorm。当前 `V=66,C=128,S=64,N=4` 时，共有 **810,050** 个独立参数；权重共享比保留两份独立权重减少 `V*C = 8,448` 个参数。

## 7. 输出与 next-token loss

`lm_head` 输出原始 logits `[B,T,V]`。每个位置对应 V 个候选字符的分数。训练样本的 target 相对输入向后错一位，因此位置 t 的输出用于预测该位置之后的字符。

计算交叉熵时，临时把 logits 展平成 `[B*T,V]`，把 target 展平成 `[B*T]`。交叉熵内部完成 log-softmax，并对所有位置取平均，得到形状为 `[]` 的标量 loss。返回的 logits 仍保持 `[B,T,V]`。

`forward` 始终返回 `(logits, loss)`：传入 target 时计算 loss，未传入时 loss 为 `None`。是否提供 target 与 `train()` / `eval()` 模式分别控制不同的行为。

## 8. 数据、验证与朴素生成

文本来自 `data/input.txt`，使用字符级 `CharTokenizer` 建词表和编码。先将完整 ID 序列按前 90%、后 10% 划分为训练和验证数据，再分别构建 `TextDataset`。每个样本取连续的 `T+1` 个 ID，形成相差一个位置的输入与标签；当前训练时 `T=S=64`。

训练采用 AdamW，学习率为 `3e-4`，训练脚本配置为 2000 步。验证使用独立的验证数据，在 `eval()` 和 `no_grad()` 下对多个 batch 的 loss 求平均，期间不更新参数。

生成同样使用 `eval()` 和 `no_grad()`，按以下数据流重复预测：

```text
full sequence [B,L]
        |
        v
latest min(L,S) tokens [B,T]
        |
        v
GPT -> logits [B,T,V]
        |
        v
last-position logits [B,V]
        |
        v
softmax -> probabilities [B,V]
        |
        v
multinomial -> next ID [B,1]
        |
        v
append to full sequence [B,L+1]
        |
        +----> repeat
```

完整序列始终保留全部生成结果，模型每轮只接收最近最多 S 个 token，并重新计算这个窗口内的所有位置。窗口内的位置编号每轮从 0 开始，因此模型的单次输入长度始终不超过位置嵌入表的容量。

当前 prompt 为 `First Citizen:`，长度 14，生成时 `B=1`。追加 300 个新字符后，将完整的 314 个 ID 解码成文本。概率采样本身具有随机性，`eval()` 只关闭 dropout 等模块的训练行为。

## 9. 当前配置的具体 shape

使用 `B=32,T=64,C=128,V=66,H=4,D=32,N=4` 时：

| 张量或阶段 | 形状 |
|---|---|
| 输入 idx / target | `[32,64]` |
| token embedding | `[32,64,128]` |
| position embedding | `[64,128]` |
| embedding 相加 / 每个 Block 的输入输出 | `[32,64,128]` |
| QKV 联合投影 | `[32,64,384]` |
| 分头后的 Q / K / V | 各为 `[32,4,64,32]` |
| attention scores / wei | `[32,4,64,64]` |
| MLP 扩展后的特征 | `[32,64,512]` |
| 最终 LayerNorm 输出 | `[32,64,128]` |
| logits | `[32,64,66]` |
| 交叉熵接收的 logits / target | `[2048,66]` / `[2048]` |
| loss | `[]`，标量 |
