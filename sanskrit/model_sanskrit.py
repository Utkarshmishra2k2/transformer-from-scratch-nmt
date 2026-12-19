"""
Transformer from scratch (Vaswani et al., 2017) in plain PyTorch tensor ops.

No nn.Module, no nn.MultiheadAttention, no torch.optim. Parameters are plain
tensors stored in nested dicts. Autograd is the only PyTorch machinery used.

Contents: parameter init, sinusoidal positions, masks, multi-head attention,
encoder/decoder, label-smoothed loss, Noam schedule, Adam, gradient clipping,
greedy decoding, and beam search with the GNMT length penalty.
"""
import math

import torch
import torch.nn.functional as F

PAD, UNK, BOS, EOS = 0, 1, 2, 3


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
def _xavier(fan_in, fan_out, device):
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    w = (torch.rand(fan_in, fan_out, device=device) * 2 - 1) * bound
    return w.requires_grad_()


def _zeros(n, device):
    return torch.zeros(n, device=device, requires_grad=True)


def _ones(n, device):
    return torch.ones(n, device=device, requires_grad=True)


def _attn_params(d, device):
    return {k: _xavier(d, d, device) for k in ("wq", "wk", "wv", "wo")}


def _ln_params(d, device):
    return {"g": _ones(d, device), "b": _zeros(d, device)}


def _ffn_params(d, d_ff, device):
    return {
        "w1": _xavier(d, d_ff, device), "b1": _zeros(d_ff, device),
        "w2": _xavier(d_ff, d, device), "b2": _zeros(d, device),
    }


def init_params(vocab_size, cfg, device):
    """One shared embedding matrix is used for the source embedding, the target
    embedding and the output projection (weight tying, as in the paper for a
    shared BPE vocabulary). Weight matrices use (in, out) layout everywhere."""
    d, d_ff, n = cfg["d_model"], cfg["d_ff"], cfg["n_layers"]
    emb = (torch.randn(vocab_size, d, device=device) * d ** -0.5).requires_grad_()
    enc = [{"attn": _attn_params(d, device), "ln1": _ln_params(d, device),
            "ffn": _ffn_params(d, d_ff, device), "ln2": _ln_params(d, device)}
           for _ in range(n)]
    dec = [{"self": _attn_params(d, device), "ln1": _ln_params(d, device),
            "cross": _attn_params(d, device), "ln2": _ln_params(d, device),
            "ffn": _ffn_params(d, d_ff, device), "ln3": _ln_params(d, device)}
           for _ in range(n)]
    return {"emb": emb, "enc": enc, "dec": dec}


def flatten_params(tree):
    """Flat, de-duplicated list of tensors in a nested dict/list of params."""
    out, seen = [], set()

    def walk(x):
        if isinstance(x, torch.Tensor):
            if id(x) not in seen:
                seen.add(id(x))
                out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(tree)
    return out


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
_PE_CACHE = {}


def sinusoidal_pe(max_len, d_model, device):
    key = (max_len, d_model, str(device))
    if key not in _PE_CACHE:
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        _PE_CACHE[key] = pe.to(device)
    return _PE_CACHE[key]


def pad_mask(ids):
    """(B, L) ids -> (B, 1, 1, L) bool, True where the token is real."""
    return (ids != PAD)[:, None, None, :]


def causal_mask(length, device):
    """(1, 1, L, L) bool, True on and below the diagonal."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))[None, None]


def dropout(x, p, training):
    """Inverted dropout written by hand."""
    if not training or p == 0.0:
        return x
    keep = torch.rand_like(x) >= p
    return x * keep.to(x.dtype) / (1.0 - p)


def layer_norm(x, p, eps=1e-6):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return p["g"] * (x - mean) / torch.sqrt(var + eps) + p["b"]


def feed_forward(x, p):
    return torch.relu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def multi_head_attention(q_in, kv_in, p, n_heads, mask, drop_p, training):
    """Returns (output, attention_weights[B, heads, Lq, Lk])."""
    B, Lq, D = q_in.shape
    Lk = kv_in.shape[1]
    dk = D // n_heads
    q = (q_in @ p["wq"]).view(B, Lq, n_heads, dk).transpose(1, 2)
    k = (kv_in @ p["wk"]).view(B, Lk, n_heads, dk).transpose(1, 2)
    v = (kv_in @ p["wv"]).view(B, Lk, n_heads, dk).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)
    scores = scores.masked_fill(~mask, -1e9)
    weights = torch.softmax(scores, dim=-1)
    ctx = dropout(weights, drop_p, training) @ v
    ctx = ctx.transpose(1, 2).reshape(B, Lq, D)
    return ctx @ p["wo"], weights


def _embed(emb, ids, d_model, drop_p, training):
    x = emb[ids] * math.sqrt(d_model)
    x = x + sinusoidal_pe(512, d_model, ids.device)[: ids.size(1)]
    return dropout(x, drop_p, training)


# --------------------------------------------------------------------------
# Encoder / decoder / full model
# --------------------------------------------------------------------------
def encode(params, src, cfg, training=False):
    d, h, p = cfg["d_model"], cfg["n_heads"], cfg["dropout"]
    mask = pad_mask(src)
    x = _embed(params["emb"], src, d, p, training)
    for lp in params["enc"]:
        a, _ = multi_head_attention(x, x, lp["attn"], h, mask, p, training)
        x = layer_norm(x + dropout(a, p, training), lp["ln1"])
        f = feed_forward(x, lp["ffn"])
        x = layer_norm(x + dropout(f, p, training), lp["ln2"])
    return x, mask


def decode(params, tgt_in, memory, src_mask, cfg, training=False, attn_store=None):
    """Returns logits (B, Lt, V). If attn_store is a list, cross-attention
    weights of every decoder layer are appended to it."""
    d, h, p = cfg["d_model"], cfg["n_heads"], cfg["dropout"]
    mask = pad_mask(tgt_in) & causal_mask(tgt_in.size(1), tgt_in.device)
    y = _embed(params["emb"], tgt_in, d, p, training)
    for lp in params["dec"]:
        a, _ = multi_head_attention(y, y, lp["self"], h, mask, p, training)
        y = layer_norm(y + dropout(a, p, training), lp["ln1"])
        a, w = multi_head_attention(y, memory, lp["cross"], h, src_mask, p, training)
        if attn_store is not None:
            attn_store.append(w)
        y = layer_norm(y + dropout(a, p, training), lp["ln2"])
        f = feed_forward(y, lp["ffn"])
        y = layer_norm(y + dropout(f, p, training), lp["ln3"])
    return y @ params["emb"].T  # tied output projection


def forward(params, src, tgt_in, cfg, training=False):
    memory, src_mask = encode(params, src, cfg, training)
    return decode(params, tgt_in, memory, src_mask, cfg, training)


# --------------------------------------------------------------------------
# Loss, schedule, optimizer
# --------------------------------------------------------------------------
def label_smoothed_loss(logits, gold, smoothing):
    """Returns (smoothed_loss, nll), both averaged over non-pad tokens.
    The smoothed target puts (1 - smoothing) on the gold token and spreads
    `smoothing` uniformly over the vocabulary."""
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    uniform = -logp.mean(-1)
    loss = (1.0 - smoothing) * nll + smoothing * uniform
    keep = (gold != PAD).to(loss.dtype)
    n = keep.sum().clamp(min=1.0)
    return (loss * keep).sum() / n, (nll * keep).sum() / n


def noam_lr(step, d_model, warmup, factor=1.0):
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


class Adam:
    """Adam with bias correction, implemented from the update equations."""

    def __init__(self, params, betas=(0.9, 0.98), eps=1e-9):
        self.params = params
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr):
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            denom = (v / c2).sqrt_().add_(self.eps)
            p.addcdiv_(m / c1, denom, value=-lr)


@torch.no_grad()
def clip_grad_norm(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g ** 2).sum() for g in grads))
    scale = max_norm / (total + 1e-6)
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return float(total)


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------
def length_penalty(length, alpha):
    """GNMT length penalty (Wu et al., 2016)."""
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def greedy_decode(params, src, cfg, max_len=100):
    """Batched greedy search. Returns (B, T) ids without BOS (EOS/PAD padded)."""
    memory, src_mask = encode(params, src, cfg)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = decode(params, ys, memory, src_mask, cfg)[:, -1]
        nxt = logits.argmax(-1).masked_fill(done, PAD)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if bool(done.all()):
            break
    return ys[:, 1:]


@torch.no_grad()
def beam_search(params, src, cfg, beam=4, alpha=0.6, max_len=100):
    """Beam search for ONE source sentence (src has shape (1, Ls)).
    Hypotheses are ranked by log-prob / GNMT length penalty. Returns a list of ids."""
    memory, src_mask = encode(params, src, cfg)
    V = params["emb"].size(0)
    seqs = torch.full((1, 1), BOS, dtype=torch.long, device=src.device)
    scores = torch.zeros(1, device=src.device)
    finished = []
    for _ in range(max_len):
        k = seqs.size(0)
        logits = decode(params, seqs, memory.expand(k, -1, -1),
                        src_mask.expand(k, -1, -1, -1), cfg)[:, -1]
        cand = scores[:, None] + F.log_softmax(logits, dim=-1)
        top_s, top_i = cand.reshape(-1).topk(min(2 * beam, cand.numel()))
        keep_seqs, keep_scores = [], []
        for s, i in zip(top_s.tolist(), top_i.tolist()):
            b, t = divmod(i, V)
            new = torch.cat([seqs[b], torch.tensor([t], device=src.device)])
            if t == EOS:
                finished.append((new[1:-1].tolist(), s))
            else:
                keep_seqs.append(new)
                keep_scores.append(s)
            if len(keep_seqs) == beam:
                break
        if not keep_seqs or len(finished) >= beam:
            break
        seqs = torch.stack(keep_seqs)
        scores = torch.tensor(keep_scores, device=src.device)
    if not finished:
        finished = [(seqs[i, 1:].tolist(), float(scores[i])) for i in range(seqs.size(0))]
    best = max(finished, key=lambda f: f[1] / length_penalty(len(f[0]) + 1, alpha))
    return best[0]


@torch.no_grad()
def beam_search_batch(params, src, cfg, beam=4, alpha=0.6, max_len=100):
    """Batched beam search over B source sentences at once (src: (B, Ls)).

    Beams that emit <eos> are frozen (they can only emit padding at no cost),
    and all candidates are ranked by log-prob divided by the GNMT length penalty,
    so short hypotheses do not crowd out longer, better ones. An empty
    translation is never allowed (<eos> is blocked at the first step). Returns a list of
    B id lists without <bos>/<eos>. With beam=1 this equals greedy decoding."""
    B, K, dev = src.size(0), beam, src.device
    V = params["emb"].size(0)
    memory, src_mask = encode(params, src, cfg)
    memory = memory.repeat_interleave(K, dim=0)
    src_mask = src_mask.repeat_interleave(K, dim=0)
    seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.zeros(B, K, device=dev)
    scores[:, 1:] = -1e9  # at step 0 only the first beam of each sentence is live
    finished = torch.zeros(B * K, dtype=torch.bool, device=dev)
    lengths = torch.zeros(B * K, device=dev)
    base = (torch.arange(B, device=dev) * K).unsqueeze(1)
    zero = torch.zeros((), device=dev)
    ninf = torch.full((), float("-inf"), device=dev)
    for step in range(max_len):
        logp = F.log_softmax(decode(params, seqs, memory, src_mask, cfg)[:, -1], dim=-1)
        if step == 0:
            logp[:, EOS] = float("-inf")  # never allow an empty translation
        logp = logp.masked_fill(finished.unsqueeze(1), float("-inf"))
        logp[:, PAD] = torch.where(finished, zero, ninf)
        cand = scores.view(-1, 1) + logp                         # raw log-prob, (B*K, V)
        new_len = lengths + (~finished).float()
        norm = cand / length_penalty(new_len, alpha).unsqueeze(1)
        _, top_i = norm.view(B, K * V).topk(K, dim=1)
        scores = cand.view(B, K * V).gather(1, top_i)
        beam_idx, tok = top_i // V, top_i % V
        sel = (base + beam_idx).view(-1)
        prev_fin = finished[sel]
        seqs = torch.cat([seqs[sel], tok.view(-1, 1)], dim=1)
        lengths = lengths[sel] + (~prev_fin).float()
        finished = prev_fin | (tok.view(-1) == EOS)
        if bool(finished.all()):
            break
    best = (scores / length_penalty(lengths, alpha).view(B, K)).argmax(1)
    out = []
    for b in range(B):
        ids = []
        for t in seqs[b * K + int(best[b]), 1:].tolist():
            if t == EOS:
                break
            if t != PAD:
                ids.append(t)
        out.append(ids)
    return out
