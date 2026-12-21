import torch

from week06_kv.generate_cached import generate_cached, generate_naive
from week06_kv.model import GPT, GPTConfig


@torch.no_grad()
def test_cache_logits_equivalence():
    B = 2
    T = 8
    C = 32
    H = 4
    V = 30
    t0 = 3
    config = GPTConfig(vocab_size=V, n_embd=C, n_heads=H)
    torch.manual_seed(0)
    model = GPT(config)
    model.eval()
    tokens = torch.randint(0, V, (B, T))
    full_logits, _ = model(tokens)
    inputs = tokens[:, :t0]
    cached_logits, new_kv = model(inputs, past_kv=None, use_cache=True)
    cached_logits = cached_logits[:, -1:, :]
    for i in range(t0, T):
        step_logits, new_kv = model(
            tokens[:, i : i + 1], past_kv=new_kv, use_cache=True
        )
        cached_logits = torch.cat((cached_logits, step_logits), dim=-2)
    torch.testing.assert_close(
        full_logits[:, t0 - 1 :],
        cached_logits,
        rtol=1e-4,
        atol=1e-5,
    )


def test_cache_greedy_equivalence():
    B = 2
    T = 8
    C = 32
    H = 4
    V = 30
    config = GPTConfig(vocab_size=V, n_embd=C, n_heads=H)
    torch.manual_seed(0)
    model = GPT(config)
    model.eval()
    idx = torch.randint(0, V, (B, T))
    naive_idx = generate_naive(model, idx, 50)
    cached_idx = generate_cached(model, idx, 50)
    assert torch.equal(naive_idx, cached_idx)
