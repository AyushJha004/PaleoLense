"""Glyph segmentation: classical CV + real-manuscript preprocessing.

Supports deskewing, background-illumination normalization, projection-profile
line segmentation, and horizontal/vertical merging of broken strokes or
diacritics (essential for real palm-leaf manuscripts and inscriptions).
"""
import numpy as np
import cv2


def to_grayscale(img):
    """Convert BGR/RGB/RGBA or grayscale array to uint8 grayscale."""
    if img.ndim == 2:
        return img.astype(np.uint8)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def normalize_background(gray, kernel_size=51):
    """Estimate uneven palm-leaf/stone illumination via morphological closing."""
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
    norm = cv2.divide(gray.astype(np.float32), np.maximum(bg.astype(np.float32), 1.0), scale=255.0)
    return np.clip(norm, 0, 255).astype(np.uint8)


def binarize(gray, real_scan=False):
    """Binarize manuscript/inscription into white-ink-on-black mask."""
    if real_scan:
        gray = normalize_background(gray)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    block = 41 if min(g.shape) > 80 else 21
    b = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 12
    )
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    b = cv2.morphologyEx(
        b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    return b


def estimate_skew(binary, max_angle=12.0, step=0.5):
    """Estimate text-line skew angle (degrees) by maximizing horizontal projection variance."""
    h, w = binary.shape
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(binary, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)
    angles = np.arange(-max_angle, max_angle + 1e-6, step)
    best_angle, best_score = 0.0, -1.0
    center = (small.shape[1] / 2.0, small.shape[0] / 2.0)
    for ang in angles:
        M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
        proj = rot.sum(axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(ang)
    return best_angle


def deskew(gray, max_angle=12.0):
    """Deskew grayscale image and return (deskewed_gray, angle_deg)."""
    b = binarize(gray, real_scan=True)
    ang = estimate_skew(b, max_angle=max_angle)
    if abs(ang) < 0.4:
        return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    border = int(np.median(gray))
    rot = cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border
    )
    return rot, ang


def segment_lines(binary, min_line_height=14, min_ink_ratio=0.05):
    """Find horizontal text-line bands [(y0, y1), ...] using horizontal projection profile."""
    proj = (binary > 0).sum(axis=1).astype(np.float32)
    if proj.max() == 0:
        return [(0, binary.shape[0])]
    smooth = cv2.GaussianBlur(proj[:, None], (1, 11), 0).ravel()
    thresh = max(1.0, min_ink_ratio * float(smooth.max()))
    active = smooth > thresh

    bands = []
    in_band = False
    start = 0
    for y, flag in enumerate(active):
        if flag and not in_band:
            start = y
            in_band = True
        elif not flag and in_band:
            if y - start >= min_line_height:
                bands.append((max(0, start - 3), min(binary.shape[0], y + 3)))
            in_band = False
    if in_band and len(active) - start >= min_line_height:
        bands.append((max(0, start - 3), binary.shape[0]))
    return bands or [(0, binary.shape[0])]


def _merge_boxes(boxes, x_overlap_frac=0.35, max_x_gap=6):
    """Merge vertically aligned components (e.g. broken strokes or Indic diacritics)."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [list(boxes[0])]
    for x, y, w, h in boxes[1:]:
        px, py, pw, ph = merged[-1]
        # Horizontal overlap or very small horizontal gap within the same vertical band
        overlap = min(px + pw, x + w) - max(px, x)
        min_w = max(1, min(pw, w))
        v_gap = max(0, max(py, y) - min(py + ph, y + h))
        if (overlap / min_w >= x_overlap_frac or (x - (px + pw)) <= max_x_gap) and v_gap <= max(ph, h) * 0.6:
            nx = min(px, x)
            ny = min(py, y)
            nx2 = max(px + pw, x + w)
            ny2 = max(py + ph, y + h)
            merged[-1] = [nx, ny, nx2 - nx, ny2 - ny]
        else:
            merged.append([x, y, w, h])
    return [tuple(b) for b in merged]


def segment(
    gray,
    min_area=120,
    max_area=6000,
    real_scan=False,
    use_line_profiles=False,
    merge_components=False,
):
    """Segment grayscale image into glyph dicts: {crop, bbox, centroid, [line, pos]}.

    When real_scan=True, applies background normalization.
    When use_line_profiles=True, segments line-by-line via projection profiles.
    When merge_components=True, merges vertically aligned fragments/diacritics.
    """
    b = binarize(gray, real_scan=real_scan)

    if not use_line_profiles:
        n, lab, stats, cents = cv2.connectedComponentsWithStats(b, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a < min_area or a > max_area or w < 8 or h < 8:
                continue
            if w / h > 6 or h / w > 6:  # fibres / ruling lines
                continue
            out.append(
                dict(
                    crop=(lab[y : y + h, x : x + w] == i).astype(np.uint8) * 255,
                    bbox=(int(x), int(y), int(w), int(h)),
                    centroid=(float(cents[i][0]), float(cents[i][1])),
                )
            )
        return out

    # Line-aware segmentation for real palm-leaf / inscription scans
    bands = segment_lines(b)
    out = []
    for li, (y0, y1) in enumerate(bands):
        band_bin = b[y0:y1, :]
        n, lab, stats, _ = cv2.connectedComponentsWithStats(band_bin, connectivity=8)
        raw_boxes = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a < max(25, min_area // 3) or a > max_area or w < 5 or h < 5:
                continue
            if w / h > 7 or h / w > 7:
                continue
            raw_boxes.append((int(x), int(y + y0), int(w), int(h)))
        boxes = _merge_boxes(raw_boxes) if merge_components else raw_boxes
        for pi, (x, y, w, h) in enumerate(sorted(boxes, key=lambda bx: bx[0])):
            crop = b[y : y + h, x : x + w]
            if int((crop > 0).sum()) < min_area or w < 8 or h < 8:
                continue
            out.append(
                dict(
                    crop=crop.copy(),
                    bbox=(int(x), int(y), int(w), int(h)),
                    centroid=(float(x + w / 2.0), float(y + h / 2.0)),
                    line=li,
                    pos=pi,
                )
            )
    return out


def reading_order(glyphs, line_tol=None, direction="ltr"):
    """Group into lines by y-centroid gaps, sort by reading direction ('ltr', 'rtl', 'boustrophedon')."""
    if not glyphs:
        return glyphs
    if all("line" in g and "pos" in g for g in glyphs):
        lines_map = {}
        for g in glyphs:
            lines_map.setdefault(g["line"], []).append(g)
        ordered = []
        for li in sorted(lines_map):
            rev = direction == "rtl" or (direction == "boustrophedon" and li % 2 == 1)
            ln = sorted(lines_map[li], key=lambda g: g["centroid"][0], reverse=rev)
            for pi, g in enumerate(ln):
                g["pos"] = pi
                ordered.append(g)
        return ordered
    hs = np.median([g["bbox"][3] for g in glyphs])
    line_tol = line_tol or 0.6 * hs
    gl = sorted(glyphs, key=lambda g: g["centroid"][1])
    lines, cur = [], [gl[0]]
    for g in gl[1:]:
        if g["centroid"][1] - np.mean([c["centroid"][1] for c in cur]) > line_tol:
            lines.append(cur)
            cur = [g]
        else:
            cur.append(g)
    lines.append(cur)
    ordered = []
    for li, ln in enumerate(lines):
        rev = direction == "rtl" or (direction == "boustrophedon" and li % 2 == 1)
        for pi, g in enumerate(sorted(ln, key=lambda g: g["centroid"][0], reverse=rev)):
            g["line"], g["pos"] = li, pi
            ordered.append(g)
    return ordered
