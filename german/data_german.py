"""Multi30k download, shared BPE tokenizer (SentencePiece), and batching."""
import gzip
import os
import random
import urllib.request

import sentencepiece as spm
import torch

from model_german import PAD, BOS, EOS

BASE_URL = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw/"
SPLITS = {"train": "train", "val": "val", "test": "test_2016_flickr"}


def download_multi30k(root="data"):
    os.makedirs(root, exist_ok=True)
    for name in SPLITS.values():
        for lang in ("de", "en"):
            path = os.path.join(root, f"{name}.{lang}")
            if os.path.exists(path):
                continue
            url = f"{BASE_URL}{name}.{lang}.gz"
            print("downloading", url)
            with urllib.request.urlopen(url) as r:
                data = gzip.decompress(r.read())
            with open(path, "wb") as f:
                f.write(data)


def read_split(root, split, lang):
    path = os.path.join(root, f"{SPLITS[split]}.{lang}")
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f]


def train_tokenizer(root, vocab_size, prefix):
    """Joint BPE vocabulary over both languages. Ids: pad=0 unk=1 bos=2 eos=3."""
    if not os.path.exists(prefix + ".model"):
        corpus = prefix + "_corpus.txt"
        with open(corpus, "w", encoding="utf-8") as out:
            for lang in ("de", "en"):
                for line in read_split(root, "train", lang):
                    out.write(line + "\n")
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=prefix, vocab_size=vocab_size,
            model_type="bpe", character_coverage=1.0,
            pad_id=PAD, unk_id=1, bos_id=BOS, eos_id=EOS)
    return spm.SentencePieceProcessor(model_file=prefix + ".model")


def encode_pairs(sp, src_lines, tgt_lines, max_len):
    """Each item: (src ids + EOS, decoder input = BOS + tgt, decoder target = tgt + EOS).
    The shift is done here, once, so no further shifting is needed in training."""
    pairs = []
    for s, t in zip(src_lines, tgt_lines):
        si = sp.encode(s)[: max_len - 1] + [EOS]
        ti = sp.encode(t)[: max_len - 1]
        pairs.append((si, [BOS] + ti, ti + [EOS]))
    return pairs


def _pad(seqs, device):
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (n - len(s)) for s in seqs],
                        dtype=torch.long, device=device)


def batches(pairs, batch_size, shuffle, device):
    """Yield (src, tgt_in, tgt_out). Sorting inside large chunks keeps padding low."""
    idx = list(range(len(pairs)))
    if shuffle:
        random.shuffle(idx)
    chunk = batch_size * 50
    groups = []
    for c in range(0, len(idx), chunk):
        part = sorted(idx[c:c + chunk], key=lambda i: len(pairs[i][0]))
        groups += [part[b:b + batch_size] for b in range(0, len(part), batch_size)]
    if shuffle:
        random.shuffle(groups)
    for g in groups:
        items = [pairs[i] for i in g]
        yield (_pad([i[0] for i in items], device),
               _pad([i[1] for i in items], device),
               _pad([i[2] for i in items], device))
