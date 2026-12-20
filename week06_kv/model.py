import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from week01_text_pipeline.text_pipeline.tokenizer import CharTokenizer

LayerKV = tuple[torch.Tensor, torch.Tensor]
KVCache = list[LayerKV]


def init_nn_weight(weight, mean, std):
    nn.init.normal_(weight, mean=mean, std=std)


def init_nn_bias(bias):
    if bias is not None:
        nn.init.zeros_(bias)


# GPTConfig: n_layers, n_heads, n_embd, block_size, dropout
@dataclass
class GPTConfig:
    vocab_size: int
    n_layers: int = 4
    n_heads: int = 4
    n_embd: int = 128
    block_size: int = 64
    dropout: float = 0.5


class MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        init_nn_weight(self.fc1.weight, mean=0.0, std=0.02)
        init_nn_weight(self.fc2.weight, mean=0.0, std=0.02)
        init_nn_bias(self.fc1.bias)
        init_nn_bias(self.fc2.bias)

    def forward(self, x):
        x = self.fc2(self.gelu(self.fc1(x)))
        x = self.dropout(x)
        return x


class CausalSelfAttention(nn.Module):
    tril: torch.Tensor

    def __init__(self, config) -> None:
        super().__init__()
        self.n_head = config.n_heads
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd)
        mask = torch.ones(config.block_size, config.block_size)
        mask = torch.tril(mask)
        self.register_buffer("tril", mask)
        self.attn_dropout = nn.Dropout(p=config.dropout)
        self.resid_dropout = nn.Dropout(p=config.dropout)
        init_nn_weight(self.qkv_proj.weight, mean=0.0, std=0.02)
        init_nn_weight(self.out_proj.weight, mean=0.0, std=0.02)
        init_nn_bias(self.qkv_proj.bias)
        init_nn_bias(self.out_proj.bias)

    def forward(self, x, layer_kv: LayerKV | None = None):
        B, T, C = x.shape
        D = C // self.n_head
        qkv = self.qkv_proj(x)  # [B, T, 3C]
        q, k, v = torch.chunk(qkv, 3, dim=-1)  # [B, T, C]
        q = q.view(B, T, self.n_head, D).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.n_head, D).transpose(1, 2)
        v = v.view(B, T, self.n_head, D).transpose(1, 2)
        if layer_kv is not None:
            past_k, past_v = layer_kv
            k = torch.cat((past_k, k), dim=-2)  # [B, H, past_len+T, D]
            v = torch.cat((past_v, v), dim=-2)  # [B, H, past_len+T, D]
        attn_scores = q @ k.transpose(-1, -2) * D ** (-0.5)  # [B, H, T, past_len+T]
        past_len = 0 if layer_kv is None else layer_kv[0].shape[2]
        attn_scores = attn_scores.masked_fill(
            self.tril[past_len : past_len + T, : past_len + T] == 0, float("-inf")
        )
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        attn_out = attn_weights @ v  # [B, H, T, D]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)  # [B, T, C]
        out = self.out_proj(attn_out)  # [B, T, C]
        out = self.resid_dropout(out)
        return (out, (k, v))


class LayerNorm(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(config.n_embd))
        self.beta = nn.Parameter(torch.zeros(config.n_embd))

    def forward(self, x):
        eps = 1e-5
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, correction=0, keepdim=True)
        x_bar = (x - mean) / torch.sqrt(var + eps)
        y = self.gamma * x_bar + self.beta
        return y


class Block(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.ln1 = LayerNorm(config)
        self.ln2 = LayerNorm(config)
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x, layer_kv: LayerKV):
        x_ln1 = self.ln1(x)
        x_attn, new_layer_kv = self.attn(x_ln1, layer_kv)
        x_res1 = x + x_attn
        x_ln2 = self.ln2(x_res1)
        x_mlp = self.mlp(x_ln2)
        out = x_res1 + x_mlp
        return out, new_layer_kv


class GPT(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.tok_embd = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_embd = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.ln_f = LayerNorm(config)
        init_nn_weight(self.lm_head.weight, mean=0.0, std=0.02)
        init_nn_bias(self.lm_head.bias)

    def forward(
        self,
        idx: torch.Tensor,
        target: torch.Tensor | None = None,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ):
        tok_embd = self.tok_embd(idx)
        _, T = idx.shape
        past_len = 0 if past_kv is None else past_kv[0][0].shape[2]
        positions = torch.arange(past_len, past_len + T, device=idx.device)
        pos_embd = self.pos_embd(positions)  # [T, C]
        x = tok_embd + pos_embd
        new_kv = []
        for i, block in enumerate(self.blocks):
            layer_kv = past_kv[i] if past_kv is not None else None
            x, new_layer_kv = block(x, layer_kv)
            new_kv.append(new_layer_kv)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        V = logits.shape[-1]
        if target is not None:
            loss = F.cross_entropy(logits.reshape(-1, V), target.reshape(-1))
        else:
            loss = None
        if not use_cache:
            return (logits, loss)
        else:
            return (logits, new_kv)


def get_args():
    parser = argparse.ArgumentParser(description="for GPT generation")
    parser.add_argument("--ckpt", type=Path, default="checkpoint/tinygpt.pt")
    parser.add_argument("--prompt", type=str, default="First")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=450)
    return parser.parse_args()


def sample_next_token(logits, temperature, top_k):
    if top_k == 1:
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    else:
        t_logits = logits[:, -1, :] / temperature  # [B, V]
        k = min(t_logits.shape[-1], top_k)
        top_values, _ = torch.topk(t_logits, k=k, dim=-1)
        threshold = top_values[:, -1:]  # [B, 1]
        t_logits = t_logits.masked_fill(
            t_logits < threshold, float("-inf")
        )  # [B, V] 广播机制
        prob = torch.softmax(t_logits, dim=-1)  # [B, V]
        next_id = torch.multinomial(prob, num_samples=1)  # [B, 1]
    return next_id


def generate(config):
    args = get_args()
    assert len(args.prompt) > 0
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    text = Path("data/input.txt").read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    idx = torch.tensor(tokenizer.encode(args.prompt)).unsqueeze(0)
    full_idx = idx
    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            if len(idx[0]) > config.block_size:
                idx = idx[:, len(idx[0]) - config.block_size :]
            logits, _ = model(idx)
            next_id = sample_next_token(logits, args.temperature, args.top_k)
            idx = torch.cat((idx, next_id), dim=-1)
            full_idx = torch.cat((full_idx, next_id), dim=-1)
        full_idx = full_idx[0].tolist()
        text = tokenizer.decode(full_idx)
        print(f"生成的字符串为：{text}\n")
