import pickle
import time
import numpy as np
from pathlib import Path

# ====== 配置 ======
VOCAB_PKL = "data/tinystories_vocab.pkl"          # 你的 vocab 文件路径
MERGES_PKL = "data/tinystories_merges.pkl"        # 你的 merges 文件路径
TRAIN_TXT = "data/TinyStoriesV2-GPT4-train.txt"
VALID_TXT = "data/TinyStoriesV2-GPT4-valid.txt"
TRAIN_NPY = "data/tokenids_tinys_train.npy"
VALID_NPY = "data/tokenids_tinys_valid.npy"
SPECIAL_TOKEN = "<|endoftext|>"

# ====== 加载分词器 ======
with open(VOCAB_PKL, "rb") as f:
    vocab = pickle.load(f)
with open(MERGES_PKL, "rb") as f:
    merges = pickle.load(f)

print(f"vocab size: {len(vocab)}, merges: {len(merges)}")

# ====== 构建分词器 ======
# 根据你作业里 BPE 类的接口，替换成实际的类名和构造方式
# 例如：from cs336_basics.tokenizer import Tokenizer
# tokenizer = Tokenizer(vocab, merges, special_tokens=[SPECIAL_TOKEN])

# 下面假设你的 Tokenizer 支持 encode_iterable 或 encode
# 如果类名/方法名不同，改成你自己的即可
from cs336_basics.tokenizer import Tokenizer  # 按实际路径修改

tokenizer = Tokenizer(vocab, merges, special_tokens=[SPECIAL_TOKEN])


def encode_file(txt_path: str, out_npy: str, chunk_lines: int = 100_000):
    """逐块编码文本文件，拼接后保存为 int32 .npy"""
    t0 = time.time()
    ids_list = []
    with open(txt_path, "r", encoding="utf-8") as f:
        while True:
            lines = [f.readline() for _ in range(chunk_lines)]
            lines = [l for l in lines if l]
            if not lines:
                break
            # 如果你的 Tokenizer 有 encode_iterable，直接用它更省内存
            for line in lines:
                ids_list.extend(tokenizer.encode(line))
            print(f"  {txt_path}: {len(ids_list)} tokens, {time.time()-t0:.1f}s")

    arr = np.array(ids_list, dtype=np.int32)
    np.save(out_npy, arr)
    print(f"Saved {out_npy}: shape={arr.shape}, dtype={arr.dtype}, "
          f"time={time.time()-t0:.1f}s")
    return arr


if __name__ == "__main__":
    encode_file(TRAIN_TXT, TRAIN_NPY)
    encode_file(VALID_TXT, VALID_NPY)