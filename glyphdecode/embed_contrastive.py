"""SimCLR-style contrastive CNN encoder (PyTorch).

Trains self-supervised visual representations directly on extracted glyph crops
so worn, faded, or slightly rotated variants of the same sign cluster together.
"""
import numpy as np
from .embed import normalize_crop


def _aug(x):
    import torch
    import torch.nn.functional as F

    B = x.shape[0]
    ang = (torch.rand(B) - 0.5) * 0.3
    sc = 1 + (torch.rand(B) - 0.5) * 0.2
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0] = sc * torch.cos(ang)
    th[:, 0, 1] = -sc * torch.sin(ang)
    th[:, 1, 0] = sc * torch.sin(ang)
    th[:, 1, 1] = sc * torch.cos(ang)
    th[:, :, 2] = (torch.rand(B, 2, device=x.device) - 0.5) * 0.15
    x = F.grid_sample(
        x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False
    )
    x = x * (torch.rand(B, 1, 1, 1, device=x.device) * 0.5 + 0.75)  # fading
    mask = (torch.rand_like(x) > 0.04).float()  # speckle damage
    return x * mask + 0.05 * torch.randn_like(x)


def train_encoder(crops, epochs=30, dim=32, tau=0.2, bs=128, lr=2e-3, seed=0):
    """Train a lightweight SimCLR CNN encoder on glyph crops."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    X = (
        torch.tensor(
            np.stack([normalize_crop(c) for c in crops]), dtype=torch.float32
        )[:, None]
        / 255.0
    )
    enc = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, dim),
    )
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    enc.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(bs):
            b = X[idx]
            if len(b) < 2:
                continue
            z = F.normalize(enc(torch.cat([_aug(b), _aug(b)])), dim=1)
            sim = z @ z.T / tau
            n = len(b)
            sim.fill_diagonal_(-1e9)
            tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
            loss = F.cross_entropy(sim, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval()
    return enc


def encode(enc, crops):
    """Encode glyph crops with a trained SimCLR CNN encoder."""
    import torch
    import torch.nn.functional as F

    X = (
        torch.tensor(
            np.stack([normalize_crop(c) for c in crops]), dtype=torch.float32
        )[:, None]
        / 255.0
    )
    enc.eval()
    with torch.no_grad():
        return F.normalize(enc(X), dim=1).numpy()


def embed_contrastive(crops, epochs=25, dim=32, seed=0):
    """Convenience drop-in replacement for embed.embed()."""
    if len(crops) < 4:
        from .embed import embed
        return embed(crops, dim=dim)
    enc = train_encoder(crops, epochs=epochs, dim=dim, seed=seed)
    return encode(enc, crops)
