import torch


def sample_next_token(logits, temperature, top_k):
    t_logits = logits[:, -1, :] / temperature  # [B, V]
    k = min(top_k, t_logits.size(-1))
    top_values, _ = torch.topk(t_logits, k=k, dim=-1)
    threshold = top_values[:, -1:]  # [B, 1]
    t_logits = t_logits.masked_fill(
        t_logits < threshold, float("-inf")
    )  # [B, V] 广播机制
    prob = torch.softmax(t_logits, dim=-1)  # [B, V]
    next_id = torch.multinomial(prob, num_samples=1)  # [B, 1]
    return next_id
