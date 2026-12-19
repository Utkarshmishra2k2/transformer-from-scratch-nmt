"""Itihasa (Sanskrit-English) data preparation, joint BPE tokenizer, and batching.

Itihasa (Aralikatte et al., 2021) pairs Sanskrit verses (shlokas) from the
Ramayana and Mahabharata with English translations. It is downloaded straight
from the dataset's GitHub repository, or read from local plain-text files via
--local_dir (train/val/test .sa and .en, one sentence per line).

Either way the cleaned text is written to `data/`, so every later step, and
both translation directions, read the same files.
"""
import json
import os
import random
import unicodedata
import urllib.request

import sentencepiece as spm
import torch

from model_sanskrit import BOS, EOS, PAD

BASE_URL = "https://raw.githubusercontent.com/rahular/itihasa/main/data/"
SPLITS = ("train", "val", "test")
REMOTE_SPLIT = {"train": "train", "val": "dev", "test": "test"}
LANGS = ("sa", "en")
REMOTE_LANG = {"sa": "sn", "en": "en"}  # Itihasa names Sanskrit files *.sn


def _path(root, split, lang):
    return os.path.join(root, f"{split}.{lang}")


def read_split(root, split, lang):
    with open(_path(root, split, lang), encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def _write(root, split, sa, en):
    for lang, lines in (("sa", sa), ("en", en)):
        with open(_path(root, split, lang), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def _clean(text):
    """Unicode-normalize (important for Devanagari) and collapse whitespace."""
    text = unicodedata.normalize("NFC", text).replace("\u200b", "").replace("\ufeff", "")
    return " ".join(text.split())


def _keep(sa, en, train):
    """Noise filter for training pairs. Verses are translated freely, so the
    English side is usually 2-3x longer in words than the Sanskrit side."""
    if not sa or not en:
        return False
    if not train:
        return True
    ns, ne = len(sa.split()), len(en.split())
    return ns <= 80 and ne <= 150 and 0.5 <= ne / ns <= 12.0


def _download(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    for split, remote_split in REMOTE_SPLIT.items():
        for lang, remote_lang in REMOTE_LANG.items():
            dst = _path(raw_dir, split, lang)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            url = f"{BASE_URL}{remote_split}.{remote_lang}"
            print("downloading", url)
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            with open(dst, "wb") as f:
                f.write(data)
    return raw_dir


def _from_dir(directory):
    out = {}
    for split in SPLITS:
        sa = read_split(directory, split, "sa")
        en = read_split(directory, split, "en")
        assert len(sa) == len(en), f"{split}: line counts differ ({len(sa)} vs {len(en)})"
        out[split] = list(zip(sa, en))
    return out


def prepare_data(root, max_train, seed, local_dir=None):
    """Write cleaned, de-duplicated train/val/test files for both languages."""
    os.makedirs(root, exist_ok=True)
    meta_path = os.path.join(root, "meta.json")
    want = {"max_train": max_train, "seed": seed, "source": local_dir or "itihasa"}
    have = all(os.path.exists(_path(root, s, l)) for s in SPLITS for l in LANGS)
    if have and os.path.exists(meta_path) and json.load(open(meta_path)) == want:
        return
    print("preparing data from", want["source"])
    raw = _from_dir(local_dir or _download(os.path.join(root, "raw")))

    cleaned = {}
    for split in SPLITS:
        pairs = [(_clean(s), _clean(e)) for s, e in raw[split]]
        cleaned[split] = [p for p in pairs if _keep(p[0], p[1], split == "train")]

    # Remove training pairs whose verse or translation also occurs in val/test,
    # so evaluation sentences are never seen during training.
    held_sa = {s for sp in ("val", "test") for s, _ in cleaned[sp]}
    held_en = {e for sp in ("val", "test") for _, e in cleaned[sp]}
    seen, train = set(), []
    n_dup = n_leak = 0
    for s, e in cleaned["train"]:
        if (s, e) in seen:
            n_dup += 1
        elif s in held_sa or e in held_en:
            n_leak += 1
        else:
            seen.add((s, e))
            train.append((s, e))
    print(f"  train: {len(raw['train'])} raw -> {len(train)} kept "
          f"({len(raw['train']) - len(cleaned['train'])} filtered as noisy, "
          f"{n_dup} duplicates, {n_leak} overlapping val/test)")
    if max_train:
        random.Random(seed).shuffle(train)
        train = train[:max_train]
    cleaned["train"] = train

    for split in SPLITS:
        _write(root, split, [p[0] for p in cleaned[split]], [p[1] for p in cleaned[split]])
        print(f"  {split}: {len(cleaned[split])} pairs")
    for stale in ("bpe.model", "bpe.vocab"):
        if os.path.exists(os.path.join(root, stale)):
            os.remove(os.path.join(root, stale))
    with open(meta_path, "w") as f:
        json.dump(want, f)


def train_tokenizer(root, vocab_size):
    """One joint BPE vocabulary for Sanskrit (Devanagari) and English, shared by
    both translation directions. Ids: pad=0 unk=1 bos=2 eos=3."""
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
