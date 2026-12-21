import torch


@torch.no_grad()
def generate_cached(model, idx, max_new_tokens):
    if max_new_tokens == 0:
        return idx
    # prefill
    logits, new_kv = model(idx, past_kv=None, use_cache=True)
    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    idx = torch.cat((idx, next_id), dim=-1)
    # decode
    for _ in range(max_new_tokens - 1):
        logits, new_kv = model(next_id, past_kv=new_kv, use_cache=True)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, next_id), dim=-1)
    return idx


@torch.no_grad()
def generate_naive(model, idx, max_new_tokens):
    if max_new_tokens == 0:
        return idx
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, next_id), dim=-1)
    return idx
