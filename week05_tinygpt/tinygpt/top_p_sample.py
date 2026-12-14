import torch


def top_p_sample(
    logits: torch.Tensor, p: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    restored_probs = top_p_filter(logits, p)  # [B, V]
    next_id = torch.multinomial(
        restored_probs, num_samples=1, generator=generator
    ).squeeze(-1)  # [B]
    return next_id


def top_p_filter(logits, p):
    if not 0 < p <= 1:
        raise ValueError
    logits = torch.softmax(logits, dim=-1)  # [B, V]
    if p == 1:
        return logits
    logits, token_ids = torch.sort(logits, dim=-1, descending=True)
    logits_cumsum = logits.cumsum(dim=-1)  # [B, V]
    threadholds = logits_cumsum.new_full((logits_cumsum.size(0), 1), p)  # [B, 1]
    indices = torch.searchsorted(logits_cumsum, threadholds, right=False)  # [B, 1]
    positions = torch.arange(
        logits_cumsum.size(-1), device=logits_cumsum.device
    )  # [V,]
    mask = positions[None, :] > indices  # [B, V]
    logits = logits.masked_fill(mask, 0.0)
    probs = logits / logits.sum(dim=-1, keepdim=True)  # [B, V] / [B, 1]
    restored_probs = torch.zeros_like(probs).scatter(dim=-1, index=token_ids, src=probs)
    return restored_probs
