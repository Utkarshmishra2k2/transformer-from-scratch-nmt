"""Evaluate a trained checkpoint on the Itihasa test set.

    python evaluate.py --src sa --tgt en
    python evaluate.py --src en --tgt sa

Reports BLEU and chrF++ for greedy and beam search, writes sample
translations, and draws a cross-attention heatmap.

Scoring notes
- Sanskrit joins words through sandhi and compounds, so one "word" can carry
  what English spells with many. Word-level BLEU is therefore harsh on
  Sanskrit output, and chrF++ (character n-grams) is the more informative
  number for English -> Sanskrit. Both are reported.
- Sanskrit text is split from punctuation (the danda marks "।" and "॥")
  before BLEU, in hypotheses and references alike. English uses SacreBLEU's
  default 13a tokenizer. chrF++ is computed on the raw text.
"""
import argparse
import glob
import json
import os
import re
import string

import sacrebleu
import torch

from data_sanskrit import read_split, train_tokenizer
from model_sanskrit import BOS, EOS, PAD, beam_search_batch, decode, encode, greedy_decode

NAMES = {"sa": "Sanskrit", "en": "English"}
_PUNCT = re.compile("([" + re.escape(string.punctuation + "।॥“”‘’–—…") + "])")


def indic_tokenize(text):
    return re.sub(r"\s+", " ", _PUNCT.sub(r" \1 ", text)).strip()


def score(hyps, refs, tgt):
    if tgt == "sa":
        bleu = sacrebleu.corpus_bleu([indic_tokenize(h) for h in hyps],
                                     [[indic_tokenize(r) for r in refs]], tokenize="none")
    else:
        bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
    return bleu, chrf


def strip(ids):
    out = []
    for t in ids:
        if t == EOS:
            break
        if t != PAD:
            out.append(t)
    return out


def encode_src(sp, text, max_len):
    return sp.encode(text)[: max_len - 1] + [EOS]


def _batched(sp, sources, device, max_len, batch_size, fn):
    """Run `fn(src_tensor) -> list of id lists` over length-sorted batches."""
    ids = [encode_src(sp, s, max_len) for s in sources]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    hyps = [None] * len(ids)
    n_batches = (len(order) + batch_size - 1) // batch_size
    for bi, b in enumerate(range(0, len(order), batch_size), 1):
        chunk = order[b:b + batch_size]
        n = max(len(ids[i]) for i in chunk)
        src = torch.tensor([ids[i] + [PAD] * (n - len(ids[i])) for i in chunk], device=device)
        for i, o in zip(chunk, fn(src)):
            hyps[i] = sp.decode(o)
        if bi % 50 == 0:
            print(f"  batch {bi}/{n_batches}")
    return hyps


@torch.no_grad()
def translate_greedy(params, cfg, sp, sources, device, max_len, batch_size=64):
    return _batched(sp, sources, device, max_len, batch_size,
                    lambda src: [strip(o) for o in greedy_decode(params, src, cfg, max_len).tolist()])


@torch.no_grad()
def translate_beam(params, cfg, sp, sources, device, max_len, beam, alpha, batch_size=32):
    return _batched(sp, sources, device, max_len, batch_size,
                    lambda src: beam_search_batch(params, src, cfg, beam, alpha, max_len))


def devanagari_font():
    """Find a font that can draw Devanagari, or return None."""
    import matplotlib.font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    for n in ("Noto Sans Devanagari", "Lohit Devanagari", "Mangal", "Nirmala UI",
              "Kohinoor Devanagari", "Devanagari Sangam MN", "Noto Serif Devanagari"):
        if n in names:
            return n
    for path in glob.glob("/usr/share/fonts/**/*", recursive=True):
        low = path.lower()
        if low.endswith((".ttf", ".otf")) and ("devanagari" in low or "deva" in low or "mangal" in low):
            try:
                fm.fontManager.addfont(path)
                return fm.FontProperties(fname=path).get_name()
            except Exception:
                continue
    return None


@torch.no_grad()
def plot_attention(params, cfg, sp, source, hyp_ids, device, path, max_len):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    font = devanagari_font()
    if font is None:
        print("No Devanagari font found, so the attention plot was skipped. On Linux/Colab run: "
              "apt-get install -y fonts-lohit-deva   then rerun evaluate.py")
        return
    plt.rcParams["font.family"] = font
    src_ids = encode_src(sp, source, max_len)
    src = torch.tensor([src_ids], device=device)
    tgt_in = torch.tensor([[BOS] + hyp_ids], device=device)
    memory, src_mask = encode(params, src, cfg)
    store = []
    decode(params, tgt_in, memory, src_mask, cfg, attn_store=store)
    w = store[-1][0].mean(0).cpu().numpy()  # last layer, averaged over heads
    cols = [sp.id_to_piece(i) for i in src_ids[:-1]] + ["</s>"]
    rows = [sp.id_to_piece(i) for i in hyp_ids] + ["</s>"]
    fig, ax = plt.subplots(figsize=(max(5, .5 * len(cols)), max(4, .4 * len(rows))))
    ax.imshow(w, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_xlabel(f"source ({NAMES[cfg['src']]})")
    ax.set_ylabel(f"generated ({NAMES[cfg['tgt']]})")
    ax.set_title("Decoder cross-attention, last layer, mean of heads")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="sa", choices=["sa", "en"])
    ap.add_argument("--tgt", default="en", choices=["sa", "en"])
    ap.add_argument("--ckpt", default=None, help="default: results/<src>-<tgt>/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--beam", type=int, default=4, help="1 = skip beam search")
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--max_test", type=int, default=0, help="0 = all test sentences")
    args = ap.parse_args()

    out = args.out or os.path.join("results", f"{args.src}-{args.tgt}")
    ckpt_path = args.ckpt or os.path.join(out, "best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    params, cfg = ckpt["params"], ckpt["cfg"]
    assert (cfg["src"], cfg["tgt"]) == (args.src, args.tgt), "checkpoint direction mismatch"
    sp = train_tokenizer(args.data, cfg["vocab_size"])

    sources = read_split(args.data, "test", args.src)
    refs = read_split(args.data, "test", args.tgt)
    if args.max_test:
        sources, refs = sources[: args.max_test], refs[: args.max_test]

    print(f"greedy decoding {len(sources)} sentences...")
    greedy = translate_greedy(params, cfg, sp, sources, device, args.max_len)
    bleu_g, chrf_g = score(greedy, refs, args.tgt)
    print(f"greedy: BLEU {bleu_g.score:.2f} | chrF++ {chrf_g.score:.2f}")
    beam, bleu_b, chrf_b = greedy, None, None
    if args.beam > 1:
        print(f"beam search (beam={args.beam}, alpha={args.alpha})...")
        beam = translate_beam(params, cfg, sp, sources, device, args.max_len, args.beam, args.alpha)
        bleu_b, chrf_b = score(beam, refs, args.tgt)
        print(f"beam:   BLEU {bleu_b.score:.2f} | chrF++ {chrf_b.score:.2f}")

    os.makedirs(out, exist_ok=True)
    metrics = {
        "dataset": "Itihasa test", "direction": f"{args.src}->{args.tgt}",
        "n_sentences": len(sources), "parameters": ckpt["n_params"],
        "best_epoch": ckpt["epoch"], "val_nll": ckpt["val_nll"],
        "bleu_greedy": round(bleu_g.score, 2), "chrf2_greedy": round(chrf_g.score, 2),
        "bleu_beam": round(bleu_b.score, 2) if bleu_b else None,
        "chrf2_beam": round(chrf_b.score, 2) if chrf_b else None,
        "beam_size": args.beam, "length_penalty_alpha": args.alpha,
        "bleu_signature": str(bleu_b or bleu_g),
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "translations.txt"), "w", encoding="utf-8") as f:
        for s, h, r in zip(sources, beam, refs):
            f.write(f"SRC: {s}\nHYP: {h}\nREF: {r}\n\n")

    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write("| Decoding | BLEU | chrF++ |\n|---|---|---|\n")
        f.write(f"| Greedy | {bleu_g.score:.2f} | {chrf_g.score:.2f} |\n")
        if bleu_b:
            f.write(f"| Beam search (k={args.beam}, alpha={args.alpha}) | {bleu_b.score:.2f} | {chrf_b.score:.2f} |\n")
        f.write(f"\nItihasa test ({NAMES[args.src]} to {NAMES[args.tgt]}, {len(sources)} sentences), "
                f"{ckpt['n_params'] / 1e6:.1f}M parameters, SacreBLEU.\n\n")
        f.write(f"Example translations (first 5 test sentences):\n\n| {NAMES[args.src]} | Model | Reference |\n|---|---|---|\n")
        for s, h, r in list(zip(sources, beam, refs))[:5]:
            f.write(f"| {s} | {h} | {r} |\n")

    first = next((i for i, s in enumerate(sources) if 6 <= len(s.split()) <= 12), 0)
    plot_attention(params, cfg, sp, sources[first], strip(sp.encode(beam[first])), device,
                   os.path.join(out, "attention.png"), args.max_len)
    print(f"saved metrics, translations and plots to {out}/")


if __name__ == "__main__":
    main()
