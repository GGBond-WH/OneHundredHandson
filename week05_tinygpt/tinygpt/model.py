import torch
import torch.nn.functional as F
from torch import nn

from week03_attention.CausalSelfAttention import CausalSelfAttention
from week04_gpt.layers import LayerNorm


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.Linear1 = nn.Linear(n_embd, 4 * n_embd)
        self.gelu = nn.GELU()
        self.Linear2 = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.Linear1.weight, mean=0, std=0.02)
        nn.init.normal_(self.Linear2.weight, mean=0, std=0.02)
        if self.Linear1.bias is not None:
            nn.init.zeros_(self.Linear1.bias)
        if self.Linear2.bias is not None:
            nn.init.zeros_(self.Linear2.bias)

    def forward(self, x):
        x = self.Linear1(x)
        x = self.gelu(x)
        x = self.Linear2(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(
        self, n_embd: int, n_head: int, block_size: int, dropout: float
    ) -> None:
        super().__init__()
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)

    def forward(self, x):
        x_origin = x
        x = self.ln1(x)
        x = self.attn(x)
        h = x_origin + x
        h_origin = h
        h = self.ln2(h)
        h = self.mlp(h)
        h = h_origin + h
        return h


class GPT(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.blocks = nn.ModuleList(
            [
                Block(config.n_embd, config.n_head, config.block_size, config.dropout)
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = LayerNorm(config.n_embd)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.lm_head.weight, mean=0, std=0.02)
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)
        nn.init.normal_(self.pos_emb.weight, mean=0, std=0.02)

    def forward(self, idx, target=None) -> tuple[torch.Tensor, torch.Tensor | None]:
        T = idx.shape[1]
        positions = torch.arange(0, T, device=idx.device)
        token_emb = self.tok_emb(idx)  # token.shape: [B, T, C]
        position_emb = self.pos_emb(positions)  # position.shape: [T, C]
        fusion_emb = token_emb + position_emb  # fusion.shape: [B, T, C]
        for block in self.blocks:
            fusion_emb = block(fusion_emb)
        fusion_emb = self.ln_f(fusion_emb)
        logits = self.lm_head(fusion_emb)  # logits.shape: [B, T, V]
        V = logits.shape[-1]
        if target is not None:
            loss = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1))
        else:
            loss = None
        return (logits, loss)

    def count_params(self):
        total = 0
        for params in self.parameters():
            count = params.numel()
            total += count
        return total
