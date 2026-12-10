"""Decipherment-style statistics and a small sequence language model over sign IDs."""
import numpy as np
from collections import Counter


def lines_from(glyphs, sign_ids):
    """Group clustered sign IDs into ordered lines."""
    lines = {}
    for g, s in zip(glyphs, sign_ids):
        lines.setdefault(g["line"], []).append((g["pos"], int(s)))
    return [[s for _, s in sorted(v)] for _, v in sorted(lines.items())]


def cond_entropy(lines):
    """Bigram conditional entropy H(next | prev) in bits."""
    big, uni = Counter(), Counter()
    for l in lines:
        for a, b in zip(l, l[1:]):
            big[(a, b)] += 1
            uni[a] += 1
    N = sum(big.values())
    if N == 0:
        return 0.0
    return float(-sum(c / N * np.log2(c / uni[a]) for (a, b), c in big.items()))


def _build_vocab(lines):
    signs = sorted({s for l in lines for s in l})
    BOS, EOS, MASK = "<BOS>", "<EOS>", "<MASK>"
    itos = [BOS, EOS, MASK] + signs
    stoi = {s: i for i, s in enumerate(itos)}
    return stoi, itos


def train_sequence_lm(lines, epochs=45, d_model=32, lr=5e-3, seed=0):
    """Train a tiny PyTorch GRU language model over sign sequences.

    Returns a bundle dict usable with `lm_perplexity()` and `predict_next()` /
    `infill_masked()`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    stoi, itos = _build_vocab(lines)
    V = len(itos)
    bos_id, eos_id = stoi["<BOS>"], stoi["<EOS>"]
    seqs = [
        torch.tensor([bos_id] + [stoi[s] for s in l] + [eos_id], dtype=torch.long)
        for l in lines
        if len(l) >= 2
    ]
    if not seqs or V <= 3:
        return None

    class TinySignLM(nn.Module):
        def __init__(self, vocab_size, dim):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, dim)
            self.gru = nn.GRU(dim, dim, batch_first=True)
            self.head = nn.Linear(dim, vocab_size)

        def forward(self, x):
            h, _ = self.gru(self.emb(x))
            return self.head(h)

    model = TinySignLM(V, d_model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for s in seqs:
            logits = model(s[:-1].unsqueeze(0)).squeeze(0)
            loss = F.cross_entropy(logits, s[1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return dict(model=model, stoi=stoi, itos=itos)


def lm_perplexity(bundle, lines):
    """Compute token perplexity of the trained TinySignLM on a list of lines."""
    import torch
    import torch.nn.functional as F

    if bundle is None:
        return None
    model, stoi = bundle["model"], bundle["stoi"]
    bos_id, eos_id = stoi["<BOS>"], stoi["<EOS>"]
    total_nll, total_tok = 0.0, 0
    model.eval()
    with torch.no_grad():
        for l in lines:
            if len(l) < 2:
                continue
            ids = [bos_id] + [stoi[s] for s in l if s in stoi] + [eos_id]
            if len(ids) < 3:
                continue
            s = torch.tensor(ids, dtype=torch.long)
            logits = model(s[:-1].unsqueeze(0)).squeeze(0)
            nll = F.cross_entropy(logits, s[1:], reduction="sum")
            total_nll += float(nll.item())
            total_tok += len(ids) - 1
    return float(np.exp(total_nll / max(1, total_tok)))


def predict_next(bundle, prefix_signs, top_k=5):
    """Predict top-k next sign IDs given a prefix of sign IDs."""
    import torch
    import torch.nn.functional as F

    if bundle is None:
        return []
    model, stoi, itos = bundle["model"], bundle["stoi"], bundle["itos"]
    ids = [stoi["<BOS>"]] + [stoi[s] for s in prefix_signs if s in stoi]
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(x)[0, -1], dim=0).numpy()
    ranked = []
    for idx in np.argsort(-probs):
        tok = itos[idx]
        if tok in ("<BOS>", "<EOS>", "<MASK>"):
            continue
        ranked.append((int(tok), float(probs[idx])))
        if len(ranked) >= top_k:
            break
    return ranked


def analyse(lines, rng=None, top=8, train_lm=False):
    """Compute sign frequencies, positional stats, PMI pairs, and optional LM perplexity."""
    rng = rng or np.random.default_rng(0)
    freq = Counter(s for l in lines for s in l)
    N = sum(freq.values())
    if N == 0:
        return dict(
            n_signs=0,
            n_tokens=0,
            freq=[],
            H_cond=0.0,
            H_cond_shuffled=0.0,
            top_pmi=[],
            top_trigrams=[],
            final_rate={},
            marker_candidates=[],
            top_initial=[],
            top_final=[],
            lm=None,
            lm_ppl=None,
            lm_ppl_shuffled=None,
        )

    first = Counter(l[0] for l in lines if l)
    last = Counter(l[-1] for l in lines if l)
    big = Counter((a, b) for l in lines for a, b in zip(l, l[1:]))
    tri = Counter((a, b, c) for l in lines for a, b, c in zip(l, l[1:], l[2:]))
    nb = max(1, sum(big.values()))
    min_pair = 5 if N >= 120 else 2
    pmi = {
        p: float(np.log2((c / nb) / ((freq[p[0]] / N) * (freq[p[1]] / N))))
        for p, c in big.items()
        if c >= min_pair
    }

    # Shuffle baseline: is there sequential structure beyond sign frequency?
    flat = [s for l in lines for s in l]
    shuf = []
    shuf_lines_last = []
    for _ in range(20):
        rng.shuffle(flat)
        i = 0
        sl = []
        for l in lines:
            sl.append(flat[i : i + len(l)])
            i += len(l)
        shuf.append(cond_entropy(sl))
        shuf_lines_last = sl

    # Line-final marker candidates: share of occurrences that are line-final, vs chance
    min_occ = 8 if N >= 120 else 3
    final_rate = {s: last[s] / freq[s] for s in freq if freq[s] >= min_occ}
    mean_len = max(1.0, float(np.mean([len(l) for l in lines if l])))
    chance = 1.0 / mean_len
    markers = sorted(
        [s for s, r in final_rate.items() if r > 4 * chance],
        key=lambda s: -final_rate[s],
    )

    lm_bundle = train_sequence_lm(lines) if train_lm else None
    lm_ppl = lm_perplexity(lm_bundle, lines) if lm_bundle else None
    lm_ppl_shuf = lm_perplexity(lm_bundle, shuf_lines_last) if lm_bundle else None

    return dict(
        n_signs=len(freq),
        n_tokens=N,
        freq=freq.most_common(),
        H_cond=cond_entropy(lines),
        H_cond_shuffled=float(np.mean(shuf)),
        top_pmi=sorted(pmi.items(), key=lambda kv: -kv[1])[:top],
        top_trigrams=tri.most_common(top),
        final_rate=final_rate,
        marker_candidates=markers,
        top_initial=first.most_common(3),
        top_final=last.most_common(5),
        lm=lm_bundle,
        lm_ppl=lm_ppl,
        lm_ppl_shuffled=lm_ppl_shuf,
    )
