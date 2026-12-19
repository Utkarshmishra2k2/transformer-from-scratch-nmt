"""Train the from-scratch Transformer on Multi30k (German -> English by default).

    python train.py                      # full run (use a GPU, e.g. Colab T4)
    python train.py --epochs 1 --max_train 2000   # quick smoke test
"""
import argparse
import csv
import os
import random
import time

import torch

from data_german import (batches, download_multi30k, encode_pairs, read_split,
                  train_tokenizer)
from model_german import (PAD, Adam, clip_grad_norm, flatten_params, forward,
                   init_params, label_smoothed_loss, noam_lr)


def run_eval(params, pairs, cfg, device, batch_size=128):
    """Validation NLL per token and next-token accuracy (teacher forced)."""
    nll_sum = correct = total = 0.0
    with torch.no_grad():
        for src, tgt_in, tgt_out in batches(pairs, batch_size, False, device):
            logits = forward(params, src, tgt_in, cfg, training=False)
            _, nll = label_smoothed_loss(logits, tgt_out, 0.0)
            keep = tgt_out != PAD
            n = keep.sum().item()
            nll_sum += nll.item() * n
            correct += ((logits.argmax(-1) == tgt_out) & keep).sum().item()
            total += n
    return nll_sum / total, correct / total


def save_curves(log_path, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], label="train (label-smoothed)")
    ax[0].plot(ep, [float(r["val_nll"]) for r in rows], label="validation NLL")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [float(r["val_acc"]) * 100 for r in rows], color="tab:green")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation token accuracy (%)"); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="de")
    ap.add_argument("--tgt", default="en")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--lr_factor", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--max_len", type=int, default=100)
    ap.add_argument("--max_train", type=int, default=0, help="0 = use all")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    print("device:", device)

    download_multi30k(args.data)
    sp = train_tokenizer(args.data, args.vocab_size, os.path.join(args.data, "bpe"))
    V = sp.get_piece_size()

    def load(split):
        return encode_pairs(sp, read_split(args.data, split, args.src),
                            read_split(args.data, split, args.tgt), args.max_len)

    train_pairs, val_pairs = load("train"), load("val")
    if args.max_train:
        train_pairs = train_pairs[: args.max_train]
    print(f"train pairs: {len(train_pairs)}  val pairs: {len(val_pairs)}  vocab: {V}")

    cfg = {"d_model": args.d_model, "n_heads": args.n_heads, "d_ff": args.d_ff,
           "n_layers": args.n_layers, "dropout": args.dropout,
           "src": args.src, "tgt": args.tgt, "vocab_size": V}
    params = init_params(V, cfg, device)
    plist = flatten_params(params)
    n_params = sum(p.numel() for p in plist)
    print(f"parameters: {n_params / 1e6:.2f}M")
    opt = Adam(plist)

    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_nll", "val_ppl",
                                "val_acc", "lr", "seconds"])
    best, step = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        t0, loss_sum, tok_sum = time.time(), 0.0, 0
        for src, tgt_in, tgt_out in batches(train_pairs, args.batch_size, True, device):
            step += 1
            lr = noam_lr(step, args.d_model, args.warmup, args.lr_factor)
            opt.zero_grad()
            logits = forward(params, src, tgt_in, cfg, training=True)
            loss, _ = label_smoothed_loss(logits, tgt_out, args.smoothing)
            loss.backward()
            clip_grad_norm(plist, args.clip)
            opt.step(lr)
            n = (tgt_out != PAD).sum().item()
            loss_sum += loss.item() * n
            tok_sum += n
        val_nll, val_acc = run_eval(params, val_pairs, cfg, device)
        row = [epoch, loss_sum / tok_sum, val_nll, torch.exp(torch.tensor(val_nll)).item(),
               val_acc, lr, time.time() - t0]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch:3d} | train {row[1]:.3f} | val nll {val_nll:.3f} "
              f"(ppl {row[3]:.1f}) | val acc {val_acc * 100:.1f}% | lr {lr:.2e} | {row[6]:.0f}s")
        if val_nll < best:
            best = val_nll
            torch.save({"params": params, "cfg": cfg, "epoch": epoch,
                        "val_nll": val_nll, "n_params": n_params},
                       os.path.join(args.out, "best.pt"))
    save_curves(log_path, os.path.join(args.out, "loss_curve.png"))
    print(f"done. best val nll {best:.3f}. checkpoint: {args.out}/best.pt")


if __name__ == "__main__":
    main()
