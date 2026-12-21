# bugs.md

复制到 `logs/bugs.md`。每个**真正解决过**的 bug 一条。Gate 5 要求 ≥ 5 条。

## Bug #1 · YYYY-MM-DD · <一句话标题>

- **症状**：
- **我的假设**：
- **实验**（最小复现 / 打印了什么 / 断点看了什么）：
- **根因**：
- **修复**（commit sha）：
- **回归测试**（test 名称）：
- **以后怎么防**：

<!-- 示例
## Bug #0 · 示例 · cached generation 与 no-cache 结果不同
- 症状：greedy 序列前 5 个 token 一致，之后分叉
- 我的假设：causal mask 错
- 实验：T=2 最小复现；打印两条路径的 attention 权重；发现 decode 步的 q 用了 position 0
- 根因：decode 时 RoPE position 从 0 重启
- 修复：position_ids = arange(past_len, past_len + T)
- 回归测试：test_cached_logits_match_full_logits
- 以后怎么防：任何带 position 的代码，第一条测试就是 past_len > 0 的情况
-->

## Day 38 · Decode 重复输入历史 token

- 复现时 prompt 长度为 4，前两次 forward 的输入长度为 4、5。生成第 2 个 token 时结果已与全量计算分叉，继续生成会导致位置越界。
- 历史 token 已进入缓存。修复后只把新生成的 next_id 传给下一次 forward，完整序列留作返回值。
- 回归测试为 `test_cache_greedy_equivalence`。排查时可检查 Prefill 之后每次输入长度是否为 1。

## Day 38 · 生成数量为零时多生成一个 token

- 请求生成 0 个 token 时，长度为 4 的输入变成了 5。原因是进入循环前已经执行了 Prefill 并追加了首个预测。
- 在 Prefill 前直接返回原输入。手动验证了生成 0 个 token 时没有调用模型，生成 1 个时只调用一次。

## Day 38 · 缓存路径的 logits 时间顺序颠倒

- 在 `test_cache_logits_equivalence` 中，两个张量形状一致，但 360 个元素全部不匹配。
- 每次把新 logits 拼在最前面，导致位置顺序从 7 排到 2。改为沿时间轴追加到末尾，与全量结果的位置 2 到 7 对齐。用 5 个随机种子复测通过。
