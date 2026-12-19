"""Evaluate the best checkpoint on the Multi30k 2016 test set: BLEU with greedy
and beam search, sample translations, and a cross-attention heatmap.

    python evaluate.py
"""
import argparse
import json
import os

import sacrebleu
import torch

from data_german import read_split, train_tokenizer
from model_german import (BOS, EOS, PAD, beam_search, decode, encode, greedy_decode)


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


@torch.no_grad()
def translate_greedy(params, cfg, sp, sources, device, max_len, batch_size=64):
    ids = [encode_src(sp, s, max_len) for s in sources]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    hyps = [None] * len(ids)
    for b in range(0, len(order), batch_size):
        chunk = order[b:b + batch_size]
        n = max(len(ids[i]) for i in chunk)
        src = torch.tensor([ids[i] + [PAD] * (n - len(ids[i])) for i in chunk], device=device)
        out = greedy_decode(params, src, cfg, max_len).tolist()
        for i, o in zip(chunk, out):
            hyps[i] = sp.decode(strip(o))
    return hyps


@torch.no_grad()
def translate_beam(params, cfg, sp, sources, device, max_len, beam, alpha):
    hyps = []
    for k, s in enumerate(sources):
        src = torch.tensor([encode_src(sp, s, max_len)], device=device)
        hyps.append(sp.decode(beam_search(params, src, cfg, beam, alpha, max_len)))
        if (k + 1) % 200 == 0:
            print(f"  beam search: {k + 1}/{len(sources)}")
    return hyps


@torch.no_grad()
def plot_attention(params, cfg, sp, source, hyp_ids, device, path, max_len):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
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
    ax.set_xlabel("source (German)"); ax.set_ylabel("generated (English)")
    ax.set_title("Decoder cross-attention, last layer, mean of heads")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--max_len", type=int, default=100)
    ap.add_argument("--max_test", type=int, default=0, help="0 = all 1000 sentences")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    params, cfg = ckpt["params"], ckpt["cfg"]
    sp = train_tokenizer(args.data, cfg["vocab_size"], os.path.join(args.data, "bpe"))

    sources = read_split(args.data, "test", cfg["src"])
    refs = read_split(args.data, "test", cfg["tgt"])
    if args.max_test:
        sources, refs = sources[: args.max_test], refs[: args.max_test]

    print(f"greedy decoding {len(sources)} sentences...")
    greedy = translate_greedy(params, cfg, sp, sources, device, args.max_len)
    print(f"beam search (beam={args.beam}, alpha={args.alpha})...")
    beam = translate_beam(params, cfg, sp, sources, device, args.max_len, args.beam, args.alpha)

    bleu_g = sacrebleu.corpus_bleu(greedy, [refs])
    bleu_b = sacrebleu.corpus_bleu(beam, [refs])
    print(f"BLEU greedy: {bleu_g.score:.2f}\nBLEU beam:   {bleu_b.score:.2f}")

    os.makedirs(args.out, exist_ok=True)
    metrics = {
        "dataset": "Multi30k test_2016_flickr", "direction": f"{cfg['src']}->{cfg['tgt']}",
        "n_sentences": len(sources), "parameters": ckpt["n_params"],
        "best_epoch": ckpt["epoch"], "val_nll": ckpt["val_nll"],
        "bleu_greedy": round(bleu_g.score, 2), "bleu_beam": round(bleu_b.score, 2),
        "beam_size": args.beam, "length_penalty_alpha": args.alpha,
        "sacrebleu_signature": str(bleu_b),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out, "translations.txt"), "w", encoding="utf-8") as f:
        for s, h, r in zip(sources, beam, refs):
            f.write(f"SRC: {s}\nHYP: {h}\nREF: {r}\n\n")

    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("| Decoding | BLEU |\n|---|---|\n")
        f.write(f"| Greedy | {bleu_g.score:.2f} |\n")
        f.write(f"| Beam search (k={args.beam}, alpha={args.alpha}) | {bleu_b.score:.2f} |\n\n")
        f.write(f"Multi30k test_2016_flickr ({cfg['src']}->{cfg['tgt']}, {len(sources)} sentences), "
                f"{ckpt['n_params'] / 1e6:.1f}M parameters, SacreBLEU.\n\n")
        f.write("Example translations:\n\n| German | Model | Reference |\n|---|---|---|\n")
        for s, h, r in list(zip(sources, beam, refs))[:5]:
            f.write(f"| {s} | {h} | {r} |\n")

    hyp_ids = strip(sp.encode(beam[0]))
    plot_attention(params, cfg, sp, sources[0], hyp_ids, device,
                   os.path.join(args.out, "attention.png"), args.max_len)
    print(f"saved metrics, translations and plots to {args.out}/")


if __name__ == "__main__":
    main()
