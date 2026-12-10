"""Glyph embeddings. Default: HOG + downsampled pixels -> PCA (no GPU/torch needed)."""
import numpy as np, cv2
from skimage.feature import hog
from sklearn.decomposition import PCA

S = 32

def normalize_crop(crop):
    h, w = crop.shape
    m = max(h, w) + 6
    sq = np.zeros((m, m), np.uint8)
    sq[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = crop
    return cv2.resize(sq, (S, S), interpolation=cv2.INTER_AREA)

def features(crops):
    X = []
    for c in crops:
        g = normalize_crop(c)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        f = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        small = cv2.resize(g, (12, 12), interpolation=cv2.INTER_AREA).ravel() / 255.0
        X.append(np.concatenate([f, 0.5 * small]))
    return np.array(X)

def embed(crops, dim=24):
    X = features(crops)
    Z = PCA(n_components=min(dim, len(X) - 1, X.shape[1]), whiten=True, random_state=0).fit_transform(X)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
