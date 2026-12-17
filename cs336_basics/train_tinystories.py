import numpy as np
import torch
from pathlib import Path

from cs336_basics.transformer.module import TransformerLM
from cs336_basics.training import (
    cross_entropy,
    AdamW,
    clip_grad_norm_,
    get_lr_cosine_schedule,
    save_checkpoint,
)
from cs336_basics.data import get_batch

DATA_DIR = Path("data")
TRAIN_NPY = DATA_DIR / "tokenids_tinys_train.npy"
VALID_NPY = DATA_DIR / "tokenids_tinys_valid.npy"

VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
D_MODEL = 512
NUM_LAYERS = 4
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000.0

BATCH_SIZE = 32
TOTAL_STEPS = 40000
WARMUP_STEPS = 1000
MAX_LR = 3e-4
MIN_LR = 1e-5
GRAD_CLIP = 1.0
LOG_EVERY = 100
EVAL_EVERY = 1000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model, dataset, num_batches=20):
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = get_batch(dataset, BATCH_SIZE, CONTEXT_LENGTH, DEVICE)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    train_data = np.load(TRAIN_NPY, mmap_mode="r")
    valid_data = np.load(VALID_NPY, mmap_mode="r")
    print(f"train tokens: {len(train_data)}, valid tokens: {len(valid_data)}")

    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
        device=DEVICE,
    )

    optimizer = AdamW(model.parameters(), lr=MAX_LR)

    for step in range(1, TOTAL_STEPS + 1):
        lr = get_lr_cosine_schedule(step, MAX_LR, MIN_LR, WARMUP_STEPS, TOTAL_STEPS)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, BATCH_SIZE, CONTEXT_LENGTH, DEVICE)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        if step % LOG_EVERY == 0:
            print(f"step {step}: loss={loss.item():.4f}, lr={lr:.2e}")
        if step % EVAL_EVERY == 0:
            val_loss = evaluate(model, valid_data)
            print(f"step {step}: val_loss={val_loss:.4f}")
            save_checkpoint(model, optimizer, step, "checkpoint.pt")

    save_checkpoint(model, optimizer, TOTAL_STEPS, "checkpoint_final.pt")
    print("done")


if __name__ == "__main__":
    main()