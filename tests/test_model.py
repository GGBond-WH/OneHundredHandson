import torch

from week04_gpt.model import GPT

B_T = ((1, 1), (2, 4), (2, 8))
B_T_causal = ((2, 4), (2, 8))
C = 8
V = 32

n_head = 2
block_size = 8
N = 2


def test_model_shape():
    for b_t in B_T:
        B = b_t[0]
        T = b_t[1]
        tokens = torch.randint(0, V, (B, T + 1))
        idx = tokens[:, :-1]
        target = tokens[:, 1:]
        model = GPT(V, C, n_head, block_size, N)
        model.eval()
        logits, loss = model(idx, target)
        assert logits.shape == (B, T, V)
        assert loss.ndim == 0


def test_model_causality():
    for b_t_causal in B_T_causal:
        B = b_t_causal[0]
        T = b_t_causal[1]
        tokens = torch.randint(0, V, (B, T + 1))
        idx = tokens[:, :-1]
        target = tokens[:, 1:]
        model = GPT(V, C, n_head, block_size, N)
        model.eval()
        logits, _ = model(idx, target)
        breakpt = 2
        idx_var = idx.clone()
        idx_var[:, breakpt:] = torch.randint(0, V, (B, T - breakpt))
        logits_var, _ = model(idx_var, target)
        torch.testing.assert_close(logits[:, :breakpt], logits_var[:, :breakpt])


def test_gpt_checkpoint_roundtrip(tmp_path):
    B = 2
    T = 4
    tokens = torch.randint(0, V, (B, T + 1))
    idx = tokens[:, :-1]
    model = GPT(V, C, n_head, block_size, N)
    torch.save(model.state_dict(), tmp_path / "gpt.pt")
    load_model = GPT(V, C, n_head, block_size, N)
    load_model.load_state_dict(torch.load(tmp_path / "gpt.pt", weights_only=True))
    model.eval()
    load_model.eval()
    logits, _ = model(idx)
    load_logits, _ = load_model(idx)
    torch.testing.assert_close(logits, load_logits)
