import math
import numpy as np
import torch
from cs336_basics.transformer.module import TransformerLM
from cs336_basics.training import cross_entropy, load_checkpoint
from cs336_basics.data import get_batch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONTEXT_LENGTH = 256
BATCH_SIZE = 32

valid_data = np.load("data/tokenids_tinys_valid.npy", mmap_mode="r")

model = TransformerLM(
    vocab_size=10000, context_length=CONTEXT_LENGTH,
    d_model=512, num_layers=4, num_heads=16, d_ff=1344,
    rope_theta=10000.0, device=DEVICE,
)
optimizer = torch.optim.AdamW(model.parameters())  # 占位，load_checkpoint 需要
load_checkpoint("checkpoint_final.pt", model, optimizer)

model.eval()
losses = []
with torch.no_grad():
    for _ in range(50):  # 多采几批，结果更稳
        x, y = get_batch(valid_data, BATCH_SIZE, CONTEXT_LENGTH, DEVICE)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())

avg_loss = sum(losses) / len(losses)
perplexity = math.exp(avg_loss)
print(f"val_loss={avg_loss:.4f}, perplexity={perplexity:.2f}")