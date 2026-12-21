import pytest
import torch

from week06_kv.decoder import AutoregressiveDecoder
from week06_kv.generate_cached import generate_naive
from week06_kv.model import GPT, GPTConfig

config = GPTConfig(
    vocab_size=30,
    n_layers=2,
    n_heads=4,
    n_embd=32,
    block_size=32,
    dropout=0.0,
)

B = 2
T = 8
max_new_tokens = 16

torch.manual_seed(0)
model = GPT(config)
model.eval()


def test_greedy_equivalence():
    idx = torch.randint(0, config.vocab_size, (B, T))
    decoder = AutoregressiveDecoder(model, max_new_tokens)
    logits = decoder.prefill(idx)
    next_id = logits.argmax(dim=-1, keepdim=True)
    decoder_idx = torch.cat((idx, next_id), dim=-1)
    for _ in range(max_new_tokens - 1):
        logits = decoder.step(next_id)
        next_id = logits.argmax(dim=-1, keepdim=True)
        decoder_idx = torch.cat((decoder_idx, next_id), dim=-1)
    naive_idx = generate_naive(model, idx, max_new_tokens)
    assert torch.equal(decoder_idx, naive_idx)


def test_step_before_prefill():
    idx = torch.randint(0, config.vocab_size, (B, 1))
    decoder = AutoregressiveDecoder(model, max_new_tokens)
    with pytest.raises(RuntimeError):
        decoder.step(idx)


def test_repeat_prefill():
    idx = torch.randint(0, config.vocab_size, (B, T))
    decoder = AutoregressiveDecoder(model, max_new_tokens)
    decoder.prefill(idx)
    with pytest.raises(RuntimeError):
        decoder.prefill(idx)


def test_reset_prefill():
    idx = torch.randint(0, config.vocab_size, (B, T))
    decoder = AutoregressiveDecoder(model, max_new_tokens)
    decoder.prefill(idx)
    decoder.reset()
    new_decoder = AutoregressiveDecoder(model, max_new_tokens)
    logits_post = decoder.prefill(idx)
    logits_new = new_decoder.prefill(idx)
    torch.testing.assert_close(logits_post, logits_new)


def test_seq_len():
    idx = torch.randint(0, config.vocab_size, (B, T))
    token = torch.randint(0, config.vocab_size, (B, 1))
    decoder = AutoregressiveDecoder(model, max_new_tokens)
    assert decoder.seq_len == 0
    decoder.prefill(idx)
    assert decoder.seq_len == T
    for i in range(max_new_tokens):
        decoder.step(token)
        assert decoder.seq_len == T + i + 1


def test_step_rejects_multiple_tokens():
    idx = torch.randint(0, config.vocab_size, (B, T))
    step_2_tokens = torch.randint(0, config.vocab_size, (B, 2))
    decoder = AutoregressiveDecoder(model, max_new_tokens)
    decoder.prefill(idx)
    with pytest.raises(ValueError):
        decoder.step(step_2_tokens)
