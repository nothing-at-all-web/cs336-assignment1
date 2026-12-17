import os
import regex as re
from collections import defaultdict, Counter
from typing import Iterable
from multiprocessing import Pool

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _pre_tokenize(text: str, special_tokens: list[str]) -> Iterable[str]:
    """按 special token 切分后，对每段做 GPT-2 正则预分词。"""
    if not special_tokens:
        for m in re.finditer(PAT, text):
            yield m.group()
        return

    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    parts = re.split(f"({pattern})", text)
    special_set = set(special_tokens)
    for part in parts:
        if part in special_set:
            yield part
        else:
            for m in re.finditer(PAT, part):
                yield m.group()


def _count_words_in_chunk(args):
    """多进程 worker：对一个文本块做预分词，返回 Counter。"""
    chunk_text, special_tokens = args
    special_set = set(special_tokens)
    counter = Counter()
    for piece in _pre_tokenize(chunk_text, special_tokens):
        if piece in special_set:
            continue
        word = tuple(bytes([b]) for b in piece.encode("utf-8"))
        counter[word] += 1
    return counter


def _find_chunk_boundaries(file_path, special_token: bytes, num_chunks: int) -> list[int]:
    """在文件中找落在 special_token 起始位置的大致均匀切分点。"""
    file_size = os.path.getsize(file_path)
    boundaries = [0]
    if file_size == 0:
        return [0]
    chunk_size = file_size // num_chunks
    with open(file_path, "rb") as f:
        for i in range(1, num_chunks):
            target = i * chunk_size
            f.seek(target)
            buf = f.read(min(1024 * 1024, file_size - target))
            idx = buf.find(special_token)
            if idx != -1:
                boundaries.append(target + idx)
            else:
                boundaries.append(target)
    boundaries.append(file_size)
    return sorted(set(boundaries))


def _read_chunk(file_path, start, end) -> str:
    with open(file_path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    return data.decode("utf-8", errors="replace")


def _count_words_serial(text: str, special_tokens: list[str]) -> dict:
    """串行统计单个文本的词频，返回普通 dict。"""
    return dict(_count_words_in_chunk((text, special_tokens)))


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int | None = None,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """小文件串行、大文件并行预分词 + 单进程增量合并的 BPE 训练。"""

    # ---------- 1. 初始化词表 ----------
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256
    special_set = set(special_tokens)
    for tok in special_tokens:
        vocab[next_id] = tok.encode("utf-8")
        next_id += 1

    # ---------- 2. 预分词统计 word_freq ----------
    word_freq: dict[tuple[bytes, ...], int] = defaultdict(int)
    file_size = os.path.getsize(input_path)
    SERIAL_THRESHOLD = 10 * 1024 * 1024  # 10MB

    if file_size < SERIAL_THRESHOLD:
        # 小文件：直接串行，避免进程池开销，保证速度测试通过
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()
        for word, cnt in _count_words_serial(text, special_tokens).items():
            word_freq[word] += cnt
    else:
        # 大文件：按 special token 边界切块，多进程并行预分词
        anchor = special_tokens[0].encode("utf-8") if special_tokens else b"\n"
        if num_workers is None:
            num_workers = max(1, (os.cpu_count() or 4))
        boundaries = _find_chunk_boundaries(input_path, anchor, num_workers)
        chunks = [
            _read_chunk(input_path, boundaries[i], boundaries[i + 1])
            for i in range(len(boundaries) - 1)
            if boundaries[i] < boundaries[i + 1]
        ]
        if len(chunks) <= 1 or num_workers <= 1:
            for chunk in chunks:
                for word, cnt in _count_words_serial(chunk, special_tokens).items():
                    word_freq[word] += cnt
        else:
            with Pool(processes=num_workers) as pool:
                for counter in pool.imap_unordered(
                    _count_words_in_chunk,
                    [(chunk, special_tokens) for chunk in chunks],
                ):
                    for word, cnt in counter.items():
                        word_freq[word] += cnt

    # ---------- 3. 初始化 pair 计数与倒查表 ----------
    pair_counts: dict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)
    for word, freq in word_freq.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += freq
            pair_to_words[pair].add(word)

    merges: list[tuple[bytes, bytes]] = []

    # ---------- 4. 单进程增量合并 ----------
    while next_id < vocab_size:
        if not pair_counts:
            break
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
        best_freq = pair_counts[best_pair]
        if best_freq == 0:
            break

        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[next_id] = new_token
        next_id += 1

        affected_words = list(pair_to_words.get(best_pair, ()))
        for word in affected_words:
            freq = word_freq.pop(word, 0)
            if freq == 0:
                continue
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] -= freq
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                pair_to_words[pair].discard(word)
                if not pair_to_words[pair]:
                    del pair_to_words[pair]

            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    new_word.append(new_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word_freq[new_word] += freq
            for i in range(len(new_word) - 1):
                pair = (new_word[i], new_word[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(new_word)

    return vocab, merges