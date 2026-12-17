import pickle
import torch
import torch.nn.functional as F
from cs336_basics.transformer.module import TransformerLM
from cs336_basics.training import load_checkpoint
from cs336_basics.tokenizer import Tokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open("data/tinystories_vocab.pkl", "rb") as f:
    vocab = pickle.load(f)
with open("data/tinystories_merges.pkl", "rb") as f:
    merges = pickle.load(f)

# 按你 Tokenizer.__init__ 的实际签名调整
tokenizer = Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

model = TransformerLM(
    vocab_size=10000, context_length=256,
    d_model=512, num_layers=4, num_heads=16, d_ff=1344,
    rope_theta=10000.0, device=DEVICE,
)
optimizer = torch.optim.AdamW(model.parameters())
load_checkpoint("checkpoint_final.pt", model, optimizer)
model.eval()

@torch.no_grad()
def generate(prompt_ids, max_new_tokens=200, top_p=0.9, temperature=0.8):
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    for _ in range(max_new_tokens):
        logits = model(idx[:, -256:])[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        sorted_probs[cumprobs - sorted_probs > top_p] = 0
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
        next_id = sorted_idx.gather(-1, torch.multinomial(sorted_probs, 1))
        idx = torch.cat([idx, next_id], dim=1)
    return idx[0].tolist()

prompt_ids = tokenizer.encode("Once upon a time")
out_ids = generate(prompt_ids)
print(tokenizer.decode(out_ids))