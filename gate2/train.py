import csv
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn, optim

from week01_text_pipeline.text_pipeline.dataset import TextDataset


def get_batch(
    dataset: TextDataset, batch_size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_id = torch.randint(0, len(dataset), (batch_size,))
    x_batch = torch.stack([dataset[int(i)][0] for i in batch_id])
    y_batch = torch.stack([dataset[int(i)][1] for i in batch_id])
    return x_batch, y_batch


def train_loop(
    model: nn.Module,
    optimizer: optim.AdamW,
    iter_num: int,
    train_dataset: TextDataset,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
    *,
    loss_path: Path | None = None,
) -> None:
    model.train()
    model.to(device=device)
    if loss_path is not None:
        loss_path.parent.mkdir(parents=True, exist_ok=True)
        loss_file_context = loss_path.open("w", encoding="utf-8", newline="")
    else:
        loss_file_context = nullcontext()

    with loss_file_context as loss_file:
        writer = csv.writer(loss_file) if loss_file is not None else None
        if writer is not None:
            writer.writerow(["step", "loss"])

        for i in range(iter_num):
            x_batch, y_batch = get_batch(train_dataset, batch_size)
            x_batch = x_batch.to(device=device)
            y_batch = y_batch.to(device=device)
            _, loss = model(x_batch, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            should_print = i % 100 == 0
            if writer is not None or should_print:
                loss_value = loss.item()
                if writer is not None:
                    writer.writerow([i + 1, loss_value])
                if should_print:
                    print(f"train loss: {loss_value:>7f}\n")


def eval_loop(
    model: nn.Module,
    iter_num: int,
    val_dataset: TextDataset,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
) -> None:
    model.eval()
    model.to(device=device)
    eval_loss = 0
    with torch.no_grad():
        for i in range(iter_num):
            x_batch, y_batch = get_batch(val_dataset, batch_size)
            x_batch = x_batch.to(device=device)
            y_batch = y_batch.to(device=device)
            _, loss = model(x_batch, y_batch)
            eval_loss += loss

    eval_loss /= iter_num
    print(f"average loss: {eval_loss:>7f}\n")


def overfit_one_batch(
    model: nn.Module,
    optimizer: optim.AdamW,
    train_dataset: TextDataset,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> tuple[float, float]:
    model.train()
    model.to(device=device)
    origin_loss = 0.0
    loss_val = 0.0
    x_batch, y_batch = get_batch(train_dataset, batch_size)
    x_batch = x_batch.to(device=device)
    y_batch = y_batch.to(device=device)
    for i in range(200):
        _, loss = model(x_batch, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_val = float(loss.item())
        if i == 0:
            origin_loss = loss_val
        if i % 100 == 0:
            print(f"step: {i:3d} | train loss: {loss:>7f}\n")
    return origin_loss, loss_val
