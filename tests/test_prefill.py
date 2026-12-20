import torch

import week06_kv.model as gptmodel


@torch.no_grad()
def test_prefill():
    B = 2
    T = 8
    C = 32
    H = 4
    n_layer = 3
    config = gptmodel.GPTConfig(vocab_size=30, n_layers=n_layer, n_embd=C, n_heads=H)
    torch.manual_seed(24)
    model = gptmodel.GPT(config)
    idx = torch.randint(0, config.vocab_size, (B, T))
    logits, new_kv = model(idx, past_kv=None, use_cache=True)
    assert logits.shape == torch.Size([2, 8, 30])
    assert len(new_kv) == 3
    D = C // H

    for k, v in new_kv:
        assert k.shape == (B, H, T, D)
        assert v.shape == (B, H, T, D)
