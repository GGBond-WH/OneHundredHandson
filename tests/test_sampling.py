import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from week01_text_pipeline.text_pipeline.tokenizer import CharTokenizer
from week05_tinygpt.tinygpt.config import GPTConfig
from week05_tinygpt.tinygpt.model import GPT
from week05_tinygpt.tinygpt.sampling import sample_next_token


def test_little_temperature():
    logits = torch.tensor([[[4, 3, 1, 0]]]).repeat(32, 1, 1)  # [B, T, V]
    max_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
    temperature = 0.01
    top_k = 4
    next_id = sample_next_token(logits, temperature, top_k)
    torch.testing.assert_close(max_id, next_id)


def test_top_k():
    logits = torch.tensor([[[4, 3, 1, 0]]]).repeat(32, 1, 1)  # [B, T, V]
    max_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
    temperature = 1
    top_k = 1
    next_id = sample_next_token(logits, temperature, top_k)
    torch.testing.assert_close(max_id, next_id)


def test_generate_with_same_seed(tmp_path):
    corpus = "abcd"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "input.txt").write_text(corpus, encoding="utf-8")

    config = GPTConfig(
        vocab_size=CharTokenizer(corpus).vocab_size,
        n_layer=1,
        n_head=2,
        n_embd=8,
        block_size=8,
    )
    model = GPT(config)
    ckpt_path = tmp_path / "tinygpt.pt"
    torch.save({"config": asdict(config), "model": model.state_dict()}, ckpt_path)

    prompt = "ab"
    new_tokens = 20
    command = [
        sys.executable,
        "-m",
        "week05_tinygpt.tinygpt.generate",
        "--ckpt",
        str(ckpt_path),
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(new_tokens),
        "--temperature",
        "1.0",
        "--top-k",
        "4",
        "--seed",
        "42",
    ]
    project_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(project_root)}
    first, second = [
        subprocess.run(
            command,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout
        for _ in range(2)
    ]

    assert first == second
    generated_text = first.removeprefix("生成的字符串为：").strip()
    assert generated_text.startswith(prompt)
    assert len(generated_text) == len(prompt) + new_tokens


def test_topk_v():
    logits = torch.tensor([[[4, 3, 1, 0]]])  # [B, T, V]
    temperature = 1
    top_k = 10
    next_id = sample_next_token(logits, temperature, top_k)
    v = logits.size(-1)
    assert next_id.shape == (1, 1)
    assert 0 <= next_id.item() < v
