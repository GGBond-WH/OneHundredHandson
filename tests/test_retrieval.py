import math

import torch

from week04_gpt.retrieval import GPT


def test_initial_loss():
    vocab_size = 64
    block_size = 8
    B = 2
    T = 4
    n_embd = 64
    n_head = 4
    layers = 4
    dropout = 0.5
    ids = torch.randint(0, vocab_size, (B, T + 1))
    idx = ids[:, :-1]
    target = ids[:, 1:]
    gpt = GPT(vocab_size, n_embd, block_size, n_head, dropout, layers)
    gpt.eval()
    with torch.no_grad():
        _, loss = gpt(idx, target)

    assert loss is not None
    actual = loss.item()
    expected = math.log(vocab_size)
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=0.2), (
        f"initial loss={actual:.3f}, expected={expected:.3f}"
    )
