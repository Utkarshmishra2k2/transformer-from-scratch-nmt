"""IITB English-Hindi data preparation, joint BPE tokenizer, and batching.

Data comes from the Hugging Face dataset `cfilt/iitb-english-hindi`, or from
local plain-text files (train/val/test .en and .hi, one sentence per line) via
--local_dir. Either way it is first written to `data/` as plain text, so every
later step (and both translation directions) reads the same files.
"""
import json
import os
import random

import sentencepiece as spm
import torch

from model_hindi import BOS, EOS, PAD

HF_NAME = "cfilt/iitb-english-hindi"
SPLITS = ("train", "val", "test")
HF_SPLIT = {"train": "train", "val": "validation", "test": "test"}
LANGS = ("en", "hi")


def _path(root, split, lang):
    return os.path.join(root, f"{split}.{lang}")


def read_split(root, split, lang):
    with open(_path(root, split, lang), encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def _write(root, split, en, hi):
    for lang, lines in (("en", en), ("hi", hi)):
        with open(_path(root, split, lang), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def _clean(text):
    return " ".join(text.replace("\u200b", "").split())


def _keep(en, hi, train):
    """Basic noise filter. IITB is scraped from many sources and is noisy."""
    if not en or not hi:
        return False
    if not train:
        return True
    ne, nh = len(en.split()), len(hi.split())
    return ne <= 80 and nh <= 80 and 1 / 3 <= nh / ne <= 3.0


def _from_local(local_dir):
    out = {}
    for split in SPLITS:
        en = read_split(local_dir, split, "en")
        hi = read_split(local_dir, split, "hi")
        assert len(en) == len(hi), f"{split}: line counts differ"
        out[split] = list(zip(en, hi))
    return out


def _from_hf(name, max_train, seed):
    from datasets import load_dataset
    ds = load_dataset(name)
    out = {}
    for split, hf in HF_SPLIT.items():
        d = ds[hf]
        if split == "train":
            n = len(d)
            take = min(n, int(max_train * 1.3)) if max_train else n
            idx = random.Random(seed).sample(range(n), take)
            d = d.select(idx)
        out[split] = [(r["en"], r["hi"]) for r in d["translation"]]
    return out


def prepare_data(root, max_train, seed, local_dir=None, hf_name=HF_NAME):
    """Write cleaned train/val/test files for both languages into `root`."""
    os.makedirs(root, exist_ok=True)
    meta_path = os.path.join(root, "meta.json")
    want = {"max_train": max_train, "seed": seed, "source": local_dir or hf_name}
    have_files = all(os.path.exists(_path(root, s, l)) for s in SPLITS for l in LANGS)
    if have_files and os.path.exists(meta_path) and json.load(open(meta_path)) == want:
        return
    print("preparing data from", want["source"])
    raw = _from_local(local_dir) if local_dir else _from_hf(hf_name, max_train, seed)
    for split in SPLITS:
        seen, en_out, hi_out = set(), [], []
        for en, hi in raw[split]:
            en, hi = _clean(en), _clean(hi)
            if not _keep(en, hi, split == "train") or (split == "train" and (en, hi) in seen):
                continue
            seen.add((en, hi))
            en_out.append(en)
            hi_out.append(hi)
        if split == "train" and max_train:
            en_out, hi_out = en_out[:max_train], hi_out[:max_train]
        _write(root, split, en_out, hi_out)
        print(f"  {split}: {len(en_out)} pairs")
    for stale in ("bpe.model", "bpe.vocab"):
        if os.path.exists(os.path.join(root, stale)):
            os.remove(os.path.join(root, stale))
    with open(meta_path, "w") as f:
        json.dump(want, f)


def train_tokenizer(root, vocab_size):
    """One joint BPE vocabulary for English and Hindi (Devanagari). It is shared
    by both translation directions. Ids: pad=0 unk=1 bos=2 eos=3."""
    prefix = os.path.join(root, "bpe")
    if not os.path.exists(prefix + ".model"):
        corpus = prefix + "_corpus.txt"
        with open(corpus, "w", encoding="utf-8") as out:
            for lang in LANGS:
                for line in read_split(root, "train", lang):
                    out.write(line + "\n")
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=prefix, vocab_size=vocab_size,
            model_type="bpe", character_coverage=0.9995, byte_fallback=True,
            split_digits=True, pad_id=PAD, unk_id=1, bos_id=BOS, eos_id=EOS)
    return spm.SentencePieceProcessor(model_file=prefix + ".model")


def encode_pairs(sp, src_lines, tgt_lines, max_len, train):
    """Each item: (src ids + EOS, decoder input = BOS + tgt, decoder target = tgt + EOS).
    For training, pairs longer than max_len are dropped; otherwise truncated."""
    pairs = []
    for s, t in zip(src_lines, tgt_lines):
        si, ti = sp.encode(s), sp.encode(t)
        if train and (len(si) >= max_len or len(ti) >= max_len or not si or not ti):
            continue
        pairs.append((si[: max_len - 1] + [EOS], [BOS] + ti[: max_len - 1], ti[: max_len - 1] + [EOS]))
    return pairs


def _pad(seqs, device):
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (n - len(s)) for s in seqs], dtype=torch.long, device=device)


def batches(pairs, batch_size, shuffle, device):
    """Yield (src, tgt_in, tgt_out). Sorting inside large chunks keeps padding low."""
    idx = list(range(len(pairs)))
    if shuffle:
        random.shuffle(idx)
    chunk = batch_size * 50
    groups = []
    for c in range(0, len(idx), chunk):
        part = sorted(idx[c:c + chunk], key=lambda i: max(len(pairs[i][0]), len(pairs[i][1])))
        groups += [part[b:b + batch_size] for b in range(0, len(part), batch_size)]
    if shuffle:
        random.shuffle(groups)
    for g in groups:
        items = [pairs[i] for i in g]
        yield (_pad([i[0] for i in items], device),
               _pad([i[1] for i in items], device),
               _pad([i[2] for i in items], device))
