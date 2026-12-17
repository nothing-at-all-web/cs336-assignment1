import pickle
import time
import tracemalloc
from cs336_basics.bpe_trainer import train_bpe

TRAIN_PATH = "data/TinyStoriesV2-GPT4-train.txt"   # 按你的实际路径改
VOCAB_SIZE = 10_000
SPECIAL_TOKENS = ["<|endoftext|>"]

if __name__ == "__main__":
    tracemalloc.start()
    start = time.time()

    vocab, merges = train_bpe(TRAIN_PATH, VOCAB_SIZE, SPECIAL_TOKENS)

    elapsed = time.time() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    with open("data/tinystories_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open("data/tinystories_merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    print(f"训练耗时: {elapsed:.2f} 秒")
    print(f"峰值内存: {peak / 1024**3:.2f} GB")
    print(f"词表大小: {len(vocab)}, merge 数: {len(merges)}")
    print(f"最长 token: {max(vocab.values(), key=len)!r}")