"""Group glyph instances into candidate signs; pick k by silhouette if unknown."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

def cluster(Z, k=None, k_range=(8, 40)):
    def run(k):
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    if k is not None:
        return run(k), k
    best = (-1, None, None)
    for kk in range(k_range[0], min(k_range[1], len(Z) - 1) + 1):
        lab = run(kk)
        s = silhouette_score(Z, lab)
        if s > best[0]:
            best = (s, kk, lab)
    return best[2], best[1]
