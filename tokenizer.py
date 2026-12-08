import torch
from collections import Counter
from tqdm import tqdm
from array import array
import regex as re
import json
from pathlib import Path
from collections import defaultdict


PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

class BPETokenizer:
    def __init__(self, pattern: str | None = None):
        if pattern is None:
            pattern = PATTERN
        self.pattern = pattern
        self.compiled_pattern = re.compile(pattern)

        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = {}

    def merge_all(self, ids: list[int], pair: tuple[int, int], new_id: int):
        i = 0
        res: list[int] = []
        while i < len(ids):
            if i+1 < len(ids) and (ids[i], ids[i+1]) == pair:
                res.append(new_id)
                i += 2
            else:
                res.append(ids[i])
                i += 1
        return res

    def train(self, data: bytes, vocab_size: int):
        text = data.decode("utf-8", errors="ignore")
        chunk_counts = Counter(m.group(0) for m in self.compiled_pattern.finditer(text))
        word_freqs: list[tuple[list[int], int]] = [
            (list(chunk.encode("utf-8")), count)
            for chunk, count in chunk_counts.items()
        ]

        stats: Counter[tuple[int, int]] = Counter()
        pair_to_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)

        for idx, (ids, count) in enumerate(word_freqs):
            for p in zip(ids, ids[1:]):
                stats[p] += count
                pair_to_chunks[p].add(idx)


        with tqdm(total=max(0, vocab_size-len(self.vocab)), desc="训练 BPE", unit="次合并") as bar:
            while len(self.vocab) < vocab_size:
                if not stats:
                    break
                pair = max(stats, key=lambda p: stats[p])
                new_id = len(self.vocab)
                self.merges[pair] = new_id
                self.vocab.append(self.vocab[pair[0]]+self.vocab[pair[1]])

                affected = list(pair_to_chunks.pop(pair, ()))
                for idx in affected:
                    ids, count = word_freqs[idx]

                    for p in zip(ids, ids[1:]):
                        stats[p] -= count
                        if stats[p] <= 0:
                            stats.pop(p, None)
                        if p != pair:
                            pair_to_chunks[p].discard(idx)

                    new_ids = self.merge_all(ids, pair, new_id)
                    word_freqs[idx] = (new_ids, count)

                    for p in zip(new_ids, new_ids[1:]):
                        stats[p] += count
                        pair_to_chunks[p].add(idx)

                bar.set_postfix(merged=repr(self.vocab[new_id]), refresh=False)
                bar.update(1)

    def encode(self, data: bytes):
        text = data.decode("utf-8", errors="ignore")
        if not text:
            return torch.empty(0, dtype=torch.int32)
        chunked_text = self.compiled_pattern.finditer(text)

        cache: dict[str, list[int]] = {}
        res = array("i")
        with tqdm(total=max(0, len(text)), desc="BPE 编码", unit="字符", unit_scale=True, mininterval=1.0) as bar:
            for chunk in chunked_text:
                chunk_str = chunk.group(0)
                bar.update(len(chunk_str))
                if chunk_str in cache:
                    res.extend(cache[chunk_str])
                    continue
                ids = list(chunk_str.encode("utf-8"))
                while len(ids) > 1:
                    pair = min(zip(ids, ids[1:]), key=lambda pair: self.merges.get(pair, float("inf")))
                    new_id = self.merges.get(pair)
                    if new_id is None:
                        break
                    ids = self.merge_all(ids, pair, new_id)
                res.extend(ids)
                cache[chunk_str] = ids

        return torch.frombuffer(res, dtype=torch.int32)

    def decode(self, ids: list[int]):
        return b"".join(map(lambda id: self.vocab[id], ids))


def train_and_save_tokenizer(raw, path, vocab_size=512):
    tokenizer = BPETokenizer()
    tokenizer.train(raw, vocab_size)

    data = {
        "vocab": [token.hex() for token in tokenizer.vocab],
        "merges": [
            [a, b, token_id]
            for (a, b), token_id in tokenizer.merges.items()
        ],
        "pattern": tokenizer.pattern
    }
    Path(path).write_text(json.dumps(data), encoding="utf-8")

def load_tokenizer(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    tokenizer = BPETokenizer(pattern=data.get("pattern"))
    tokenizer.vocab = [bytes.fromhex(token) for token in data["vocab"]]
    tokenizer.merges = {(a, b): token_id for a, b, token_id in data["merges"]}
    return tokenizer
