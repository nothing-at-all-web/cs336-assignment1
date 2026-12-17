import os
import regex as re
from typing import Iterable, Iterator

# 与训练时完全一致的 GPT-2 预分词正则
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []

        # 反向词表：bytes -> id，用于编码时查表
        self.token_to_id = {tok_bytes: tid for tid, tok_bytes in vocab.items()}

        # merge 优先级：pair -> 创建顺序（越小越先合并）
        self.merge_rank = {pair: rank for rank, pair in enumerate(merges)}

        # special token 的 id 映射；若不在 vocab 中则追加
        self.special_to_id = {}
        next_id = max(vocab.keys()) + 1 if vocab else 0
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes in self.token_to_id:
                self.special_to_id[tok] = self.token_to_id[tok_bytes]
            else:
                self.vocab[next_id] = tok_bytes
                self.token_to_id[tok_bytes] = next_id
                self.special_to_id[tok] = next_id
                next_id += 1

        # 用于 re.split 的 special token 正则
        if self.special_tokens:
            sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
            self.special_pattern = "|".join(re.escape(t) for t in sorted_specials)
        else:
            self.special_pattern = None

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        import pickle
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)
    
    def _split_special(self, text: str) -> list[str]:
    # 按长度降序拼成交替 pattern，保证长 token 优先匹配
        sorted_specials = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(t) for t in sorted_specials)
        return re.split(f"({pattern})", text)

    # ---------- 内部：对单个 pre-token 应用 BPE merges ----------
    def _bpe(self, token_bytes: bytes) -> list[bytes]:
        """把一段字节序列按 merge 顺序合并成 token 列表。"""
        parts = [bytes([b]) for b in token_bytes]

        while len(parts) > 1:
            # 找出当前 parts 中优先级最高（rank 最小）的相邻 pair
            best_pair = None
            best_rank = float("inf")
            for i in range(len(parts) - 1):
                pair = (parts[i], parts[i + 1])
                rank = self.merge_rank.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            # 合并所有出现的 best_pair
            new_parts = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best_pair:
                    new_parts.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            parts = new_parts

        return parts

    # ---------- 编码 ----------
    def encode(self, text: str) -> list[int]:
        ids: list[int] = []

        if self.special_tokens:
            parts = self._split_special(text)
        else:
            parts = [text]

        for part in parts:
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
                continue
            for m in re.finditer(PAT, part):
                token_bytes = m.group().encode("utf-8")
                for piece in self._bpe(token_bytes):
                    tid = self.token_to_id.get(piece)
                    if tid is None:
                        for b in piece:
                            ids.append(self.token_to_id[bytes([b])])
                    else:
                        ids.append(tid)

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        惰性编码，内存恒定。通过缓存“尾部不完整的 pre-token”避免跨块切开 token。
        """
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            matches = list(re.finditer(PAT, buffer))
            if not matches:
                continue
            last_end = matches[-1].end()
            complete_text = buffer[:last_end]
            buffer = buffer[last_end:]
            yield from self.encode(complete_text)

        if buffer:
            yield from self.encode(buffer)

    # ---------- 解码 ----------
    def decode(self, ids: list[int]) -> str:
        byte_parts = []
        for tid in ids:
            tok_bytes = self.vocab.get(tid)
            if tok_bytes is None:
                # 未知 ID 用替换字符兜底
                byte_parts.append("\uFFFD".encode("utf-8"))
            else:
                byte_parts.append(tok_bytes)
        return b"".join(byte_parts).decode("utf-8", errors="replace")