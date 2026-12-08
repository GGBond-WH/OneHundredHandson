import torch
import torch.nn.functional as F
from torch import nn

from week03_attention.CausalSelfAttention import CausalSelfAttention
from week04_gpt.layers import MLP, LayerNorm


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout) -> None:
        super().__init__()
        self.ln1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_head, dropout, layers) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            Block(n_embd, n_head, block_size, dropout) for _ in range(layers)
        )
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.ln = LayerNorm(n_embd)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)

    def forward(self, idx, target=None):
        _, T = idx.shape
        positions = torch.arange(0, T, device=idx.device)
        wte = self.wte(idx)
        wpe = self.wpe(positions)
        fusion_embd = wte + wpe
        for block in self.blocks:
            fusion_embd = block(fusion_embd)
        x = self.ln(fusion_embd)
        logits = self.lm_head(x)
        V = logits.shape[-1]
        if target is not None:
            loss = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1))
        else:
            loss = None
        return (logits, loss)
