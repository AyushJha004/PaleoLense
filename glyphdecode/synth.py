"""Synthetic degraded-manuscript generator with ground truth.

Invents an alphabet of stroke glyphs and a toy 'language' (bigram Markov chain
with line-final marker signs), then renders palm-leaf-like lines with damage.
Used to validate the pipeline when no real dataset is available.
"""
import numpy as np, cv2

CELL = 56

def make_alphabet(n, rng):
    protos = []
    for _ in range(n):
        k = rng.integers(4, 7)
        pts = rng.uniform(8, CELL - 8, size=(k, 2))
        dot = rng.uniform(8, CELL - 8, size=2) if rng.random() < 0.3 else None
        protos.append((pts, dot))
    return protos

def render_glyph(proto, rng):
    pts, dot = proto
    img = np.zeros((CELL, CELL), np.uint8)
    ang = np.deg2rad(rng.uniform(-8, 8)); s = rng.uniform(0.9, 1.1)
    c = CELL / 2
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * s
    t = lambda p: ((p - c) @ R.T + c + rng.normal(0, 1.2, 2))
    P = t(pts).astype(np.int32)
    cv2.polylines(img, [P.reshape(-1, 1, 2)], False, 255, int(rng.integers(3, 5)), cv2.LINE_AA)
    if dot is not None:
        cv2.circle(img, tuple(t(dot).astype(int)), 3, 255, -1)
    return img

def make_language(n_signs, rng, n_terminal=3):
    T = rng.dirichlet(np.ones(n_signs) * 0.15, size=n_signs)   # sparse bigram structure
    terminal = rng.choice(n_signs, n_terminal, replace=False)
    return T, terminal

def sample_line(T, terminal, rng, length):
    s = [int(rng.integers(len(T)))]
    while len(s) < length - 1:
        nxt = int(rng.choice(len(T), p=T[s[-1]]))
        if nxt in terminal:  # keep markers for line end
            nxt = int(rng.choice([i for i in range(len(T)) if i not in terminal], p=None))
        s.append(nxt)
    s.append(int(rng.choice(terminal)))
    return s

def degrade(img, rng, damage):
    h, w = img.shape
    # palm-leaf background: tan gradient + horizontal fibres
    bg = np.full((h, w), 205, np.float32) + np.linspace(-15, 15, w)[None, :]
    for y in rng.integers(0, h, size=h // 6):
        bg[y:y + 1, :] -= rng.uniform(8, 22)
    ink = img.astype(np.float32) / 255.0
    out = bg * (1 - 0.85 * ink)
    # damage: holes/erasures placed ON ink pixels so strokes actually break
    ys, xs = np.nonzero(img > 128)
    for _ in range(int(damage * 600)):
        j = rng.integers(len(ys))
        r = int(rng.integers(2, 4 + int(3 * damage)))
        cv2.circle(out, (int(xs[j]), int(ys[j])), r, float(rng.uniform(190, 215)), -1)
    # stains on empty areas (segmentation distractors)
    for _ in range(int(damage * 20)):
        cv2.circle(out, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(3, 8)),
                   float(rng.uniform(150, 185)), -1)
    out = cv2.GaussianBlur(out, (0, 0), 0.8 + damage)
    out += rng.normal(0, 4 + 10 * damage, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)

def make_manuscript(n_signs=20, n_lines=40, line_len=11, damage=0.4, seed=0):
    rng = np.random.default_rng(seed)
    protos = make_alphabet(n_signs, rng)
    T, terminal = make_language(n_signs, rng)
    gap = 14
    W = line_len * (CELL + gap) + 40
    H = n_lines * (CELL + 24) + 20
    ink = np.zeros((H, W), np.uint8)
    truth = []  # (line, pos, label, cx, cy)
    for li in range(n_lines):
        seq = sample_line(T, terminal, rng, line_len)
        y0 = 10 + li * (CELL + 24)
        x = 20
        for pi, lab in enumerate(seq):
            x += int(rng.integers(-3, 4))
            g = render_glyph(protos[lab], rng)
            ink[y0:y0 + CELL, x:x + CELL] = np.maximum(ink[y0:y0 + CELL, x:x + CELL], g)
            truth.append((li, pi, lab, x + CELL / 2, y0 + CELL / 2))
            x += CELL + gap
    return degrade(ink, rng, damage), truth, terminal.tolist()
