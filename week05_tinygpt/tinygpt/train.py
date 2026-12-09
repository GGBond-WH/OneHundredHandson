import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch import optim

from week01_text_pipeline.text_pipeline.dataset import TextDataset
from week01_text_pipeline.text_pipeline.tokenizer import CharTokenizer
from week02_bigram.mini_lm.train import eval_loop, train_loop
from week05_tinygpt.tinygpt.config import GPTConfig
from week05_tinygpt.tinygpt.model import GPT


def get_args(config):
    parser = argparse.ArgumentParser(description="GPT train config\n")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=config.n_layer)
    parser.add_argument("--n-head", type=int, default=config.n_head)
    parser.add_argument("--n-embd", type=int, default=config.n_embd)
    parser.add_argument("--block-size", type=int, default=config.block_size)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--out", type=Path, help="Path to the training loss CSV")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed=seed)


def get_device(pref: str) -> torch.device:
    device = ""
    if pref == "mps":
        if torch.backends.mps.is_available():
            device = "mps"
        else:
            raise RuntimeError("已指定 --device mps，但当前 PyTorch 环境无法使用 MPS。")
    elif pref == "cuda":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            raise RuntimeError(
                "已指定 --device cuda，但当前 PyTorch 环境无法使用 cuda。"
            )
    else:
        device = pref
    return torch.device(device)


text = Path("data/input.txt").read_text(encoding="utf-8")
tokenizer = CharTokenizer(text=text)
vocab_size = tokenizer.vocab_size
args = get_args(GPTConfig)
config = GPTConfig(
    vocab_size=vocab_size,
    n_layer=args.n_layer,
    n_head=args.n_head,
    n_embd=args.n_embd,
    block_size=args.block_size,
    dropout=args.dropout,
)
args.device = get_device(args.device)
ids = tokenizer.encode(text)
split = int(len(ids) * 0.9)
train_ids = ids[:split]
val_ids = ids[split:]
set_seed(2026)
train_dataset = TextDataset(train_ids, args.block_size)
val_dataset = TextDataset(val_ids, args.block_size)
model = GPT(config)
optimizer = optim.AdamW(model.parameters(), lr=args.lr)
train_loop(
    model,
    optimizer=optimizer,
    iter_num=args.steps,
    train_dataset=train_dataset,
    device=args.device,
    batch_size=args.batch,
    loss_path=args.out,
)
ckpt_path = Path("checkpoint/tinygpt.pt")
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(
    {"model": model.state_dict(), "config": asdict(config)},
    ckpt_path,
)
eval_loop(
    model,
    iter_num=100,
    val_dataset=val_dataset,
    device=args.device,
    batch_size=args.batch,
)

# prompt = "First Citizen:"
# idx = (
#     torch.tensor(tokenizer.encode(prompt)).unsqueeze(0).to(device=args.device)
# )  # [B, T]
# idx_new = idx
# model.eval()
# model.to(device=args.device)
# with torch.no_grad():
#     for _ in range(300):
#         logits, _ = model(idx)
#         prob = torch.softmax(logits[:, -1, :], dim=-1).squeeze(1)  # [B, V]
#         next_id = torch.multinomial(prob, num_samples=1)  # [B, 1]
#         idx_new = torch.cat((idx_new, next_id), dim=-1)  # [B, T+1]
#         if len(idx_new[0]) >= args.block_size:
#             breakpt = len(idx_new[0]) - args.block_size
#             idx = idx_new[:, breakpt:]
#         else:
#             idx = idx_new
# idx_new = idx_new[0].tolist()
# text = tokenizer.decode(idx_new)
# print(f"生成的字符串为：{text}\n")
