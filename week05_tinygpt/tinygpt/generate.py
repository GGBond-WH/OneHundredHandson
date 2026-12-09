import argparse
from pathlib import Path

import torch

from week01_text_pipeline.text_pipeline.tokenizer import CharTokenizer
from week05_tinygpt.tinygpt.config import GPTConfig
from week05_tinygpt.tinygpt.model import GPT


def get_args():
    parser = argparse.ArgumentParser(description="Generate args")
    parser.add_argument("--ckpt", type=Path, default="checkpoint/tinygpt.pt")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


args = get_args()
assert len(args.prompt) > 0
text = Path("data/input.txt").read_text(encoding="utf-8")
tokenizer = CharTokenizer(text=text)
vocab_size = tokenizer.vocab_size
checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
config = GPTConfig(**checkpoint["config"])
model = GPT(config)
model.load_state_dict(checkpoint["model"])
model.eval()
idx = torch.tensor(tokenizer.encode(args.prompt)).unsqueeze(0)  # [B, T]
idx_new = idx
torch.manual_seed(args.seed)
with torch.no_grad():
    for _ in range(args.max_new_tokens):
        if len(idx_new[0]) >= config.block_size:
            breakpt = len(idx_new[0]) - config.block_size
            idx = idx_new[:, breakpt:]
        else:
            idx = idx_new
        logits, _ = model(idx)
        t_logits = logits[:, -1, :].squeeze(1) / args.temperature  # [B, V]
        k = min(args.top_k, t_logits.size(-1))
        top_values, _ = torch.topk(t_logits, k=k, dim=-1)
        threshold = top_values[:, -1:]  # [B, 1]
        t_logits = t_logits.masked_fill(
            t_logits < threshold, float("-inf")
        )  # [B, V] 广播机制
        prob = torch.softmax(t_logits, dim=-1)  # [B, V]
        next_id = torch.multinomial(prob, num_samples=1)  # [B, 1]
        idx_new = torch.cat((idx_new, next_id), dim=-1)  # [B, T+1]
idx_new = idx_new[0].tolist()
text = tokenizer.decode(idx_new)
print(f"生成的字符串为：{text}\n")
