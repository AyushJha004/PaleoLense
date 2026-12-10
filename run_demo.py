"""End-to-end demo on a synthetic degraded manuscript, with ground-truth evaluation."""
import sys, numpy as np, cv2
from collections import Counter
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from glyphdecode.synth import make_manuscript
from glyphdecode.pipeline import run, contact_sheet

damage = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4
img, truth, terminal = make_manuscript(n_signs=20, n_lines=40, line_len=11, damage=damage, seed=1)
cv2.imwrite("out/manuscript.png", img)
res = run(img)
glyphs, ids = res['glyphs'], res['ids']

# match segmented glyphs to ground truth by nearest centroid
T = np.array([[t[3], t[4]] for t in truth]); y_true, y_pred = [], []
for g, i in zip(glyphs, ids):
    d = np.hypot(*(T - np.array(g['centroid'])).T)
    j = d.argmin()
    if d[j] < 20:
        y_true.append(truth[j][2]); y_pred.append(i)
print(f"damage={damage}")
print(f"segmentation: found {len(glyphs)} / {len(truth)} true glyphs ({len(y_true)} matched)")
print(f"clusters chosen k={res['k']} (true 20) | ARI={ARI(y_true, y_pred):.3f} NMI={NMI(y_true, y_pred):.3f}")

# map clusters -> majority true label to check marker recovery
maj = {c: Counter(t for t, p in zip(y_true, y_pred) if p == c).most_common(1)[0][0] for c in set(y_pred)}
s = res['stats']
print(f"conditional entropy H(next|prev): real={s['H_cond']:.2f} bits vs shuffled={s['H_cond_shuffled']:.2f} bits  (lower = real sequential structure)")
found = {maj[c] for c in s['marker_candidates'] if c in maj}
print(f"line-final marker candidates -> true labels {sorted(found)} | true terminal signs {sorted(terminal)}")
print(f"marker recovery: {len(found & set(terminal))}/{len(terminal)} correct, {len(found - set(terminal))} false positives")
contact_sheet(glyphs, ids, "out/clusters.png")
print("wrote out/manuscript.png, out/clusters.png")
