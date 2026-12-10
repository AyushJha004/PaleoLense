"""Global reference script inventories & candidate-reading hypotheses.

Compares discovered sign clusters against rendered glyphs of related,
already-deciphered scripts across South/Southeast Asia, the Mediterranean,
the Near East, Europe, Africa, and East Asia.
Produces ranked visual hypotheses for a scholar to inspect — never definitive translations.
"""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from .embed import features, normalize_crop
from .synth import degrade

# Global reference inventories: (glyph, transliteration / phonetic value)
SCRIPT_INVENTORIES = {
    # --- South & Southeast Asia ---
    "Kannada (Old Kannada proxy)": [
        ("ಅ", "a"), ("ಆ", "ā"), ("ಇ", "i"), ("ಉ", "u"), ("ಎ", "e"), ("ಒ", "o"),
        ("ಕ", "ka"), ("ಖ", "kha"), ("ಗ", "ga"), ("ಘ", "gha"), ("ಚ", "ca"), ("ಜ", "ja"),
        ("ಟ", "ṭa"), ("ಡ", "ḍa"), ("ಣ", "ṇa"), ("ತ", "ta"), ("ದ", "da"), ("ನ", "na"),
        ("ಪ", "pa"), ("ಬ", "ba"), ("ಮ", "ma"), ("ಯ", "ya"), ("ರ", "ra"), ("ಲ", "la"),
        ("ವ", "va"), ("ಶ", "śa"), ("ಸ", "sa"), ("ಹ", "ha"), ("ಳ", "ḷa"),
    ],
    "Malayalam (Grantha / Tigalari proxy)": [
        ("അ", "a"), ("ആ", "ā"), ("ഇ", "i"), ("ഉ", "u"), ("എ", "e"), ("ഒ", "o"),
        ("ക", "ka"), ("ഖ", "kha"), ("ഗ", "ga"), ("ച", "ca"), ("ജ", "ja"), ("ട", "ṭa"),
        ("ഡ", "ḍa"), ("ണ", "ṇa"), ("ത", "ta"), ("ദ", "da"), ("ന", "na"), ("പ", "pa"),
        ("ബ", "ba"), ("മ", "ma"), ("യ", "ya"), ("ര", "ra"), ("ല", "la"), ("വ", "va"),
        ("ശ", "śa"), ("സ", "sa"), ("ഹ", "ha"), ("ള", "ḷa"),
    ],
    "Tamil": [
        ("அ", "a"), ("ஆ", "ā"), ("இ", "i"), ("உ", "u"), ("எ", "e"), ("ஒ", "o"),
        ("க", "ka"), ("ங", "ṅa"), ("ச", "ca"), ("ஞ", "ña"), ("ட", "ṭa"), ("ண", "ṇa"),
        ("த", "ta"), ("ந", "na"), ("ப", "pa"), ("ம", "ma"), ("ய", "ya"), ("ர", "ra"),
        ("ல", "la"), ("வ", "va"), ("ழ", "ḻa"), ("ள", "ḷa"), ("ற", "ṟa"), ("ன", "ṉa"),
    ],
    "Devanagari (Sanskrit / Prakrit)": [
        ("अ", "a"), ("आ", "ā"), ("इ", "i"), ("उ", "u"), ("ए", "e"), ("ओ", "o"),
        ("क", "ka"), ("ख", "kha"), ("ग", "ga"), ("घ", "gha"), ("च", "ca"), ("ज", "ja"),
        ("ट", "ṭa"), ("ड", "ḍa"), ("ण", "ṇa"), ("त", "ta"), ("द", "da"), ("न", "na"),
        ("प", "pa"), ("ब", "ba"), ("म", "ma"), ("य", "ya"), ("र", "ra"), ("ल", "la"),
        ("व", "va"), ("श", "śa"), ("स", "sa"), ("ह", "ha"),
    ],
    "Telugu": [
        ("అ", "a"), ("ఆ", "ā"), ("ఇ", "i"), ("ఉ", "u"), ("ఎ", "e"), ("ఒ", "o"),
        ("క", "ka"), ("గ", "ga"), ("చ", "ca"), ("జ", "ja"), ("ట", "ṭa"), ("డ", "ḍa"),
        ("ణ", "ṇa"), ("త", "ta"), ("ద", "da"), ("న", "na"), ("ప", "pa"), ("బ", "ba"),
        ("మ", "ma"), ("య", "ya"), ("ర", "ra"), ("ల", "la"), ("వ", "va"), ("స", "sa"), ("హ", "ha"),
    ],
    "Sinhala": [
        ("අ", "a"), ("ආ", "ā"), ("ඉ", "i"), ("උ", "u"), ("එ", "e"), ("ඔ", "o"),
        ("ක", "ka"), ("ග", "ga"), ("ච", "ca"), ("ජ", "ja"), ("ට", "ṭa"), ("ඩ", "ḍa"),
        ("ත", "ta"), ("ද", "da"), ("න", "na"), ("ප", "pa"), ("බ", "ba"), ("ම", "ma"),
        ("ය", "ya"), ("ර", "ra"), ("ල", "la"), ("ව", "va"), ("ස", "sa"), ("හ", "ha"),
    ],
    "Thai": [
        ("ก", "ko"), ("ข", "kho"), ("ค", "kho"), ("ง", "ngo"), ("จ", "cho"), ("ช", "cho"),
        ("ด", "do"), ("ต", "to"), ("ท", "tho"), ("น", "no"), ("บ", "bo"), ("ป", "po"),
        ("พ", "pho"), ("ม", "mo"), ("ย", "yo"), ("ร", "ro"), ("ล", "lo"), ("ว", "wo"),
        ("ส", "so"), ("ห", "ho"), ("อ", "o"),
    ],
    # --- Mediterranean, Near Eastern & European ---
    "Greek (Epigraphic / Linear B & Cypriot comparison)": [
        ("Α", "a"), ("Β", "b"), ("Γ", "g"), ("Δ", "d"), ("Ε", "e"), ("Ζ", "z"),
        ("Η", "ē"), ("Θ", "th"), ("Ι", "i"), ("Κ", "k"), ("Λ", "l"), ("Μ", "m"),
        ("Ν", "n"), ("Ξ", "x"), ("Ο", "o"), ("Π", "p"), ("Ρ", "r"), ("Σ", "s"),
        ("Τ", "t"), ("Υ", "u"), ("Φ", "ph"), ("Χ", "kh"), ("Ψ", "ps"), ("Ω", "ō"),
    ],
    "Latin (Old Italic / Etruscan comparison)": [
        ("A", "a"), ("B", "b"), ("C", "k/g"), ("D", "d"), ("E", "e"), ("F", "f/v"),
        ("G", "g"), ("H", "h"), ("I", "i"), ("K", "k"), ("L", "l"), ("M", "m"),
        ("N", "n"), ("O", "o"), ("P", "p"), ("Q", "q"), ("R", "r"), ("S", "s"),
        ("T", "t"), ("V", "u/v"), ("X", "ks"), ("Z", "z"),
    ],
    "Hebrew (Phoenician / Aramaic proxy, RTL)": [
        ("א", "ʾ (aleph)"), ("ב", "b"), ("ג", "g"), ("ד", "d"), ("ה", "h"), ("ו", "w"),
        ("ז", "z"), ("ח", "ḥ"), ("ט", "ṭ"), ("י", "y"), ("כ", "k"), ("ל", "l"),
        ("מ", "m"), ("נ", "n"), ("ס", "s"), ("ע", "ʿ (ayin)"), ("פ", "p"), ("צ", "ṣ"),
        ("ק", "q"), ("ר", "r"), ("ש", "š"), ("ת", "t"),
    ],
    "Arabic (Nabataean / Kufic proxy, RTL)": [
        ("ا", "ā"), ("ب", "b"), ("ت", "t"), ("ث", "th"), ("ج", "j"), ("ح", "ḥ"),
        ("خ", "kh"), ("د", "d"), ("ر", "r"), ("ز", "z"), ("س", "s"), ("ش", "sh"),
        ("ص", "ṣ"), ("ط", "ṭ"), ("ع", "ʿ"), ("ف", "f"), ("ق", "q"), ("ك", "k"),
        ("ل", "l"), ("م", "m"), ("ن", "n"), ("ه", "h"), ("و", "w"), ("ي", "y"),
    ],
    "Cyrillic (Old Church Slavonic / Glagolitic proxy)": [
        ("А", "a"), ("Б", "b"), ("В", "v"), ("Г", "g"), ("Д", "d"), ("Е", "e"),
        ("Ж", "ž"), ("З", "z"), ("И", "i"), ("К", "k"), ("Л", "l"), ("М", "m"),
        ("Н", "n"), ("О", "o"), ("П", "p"), ("Р", "r"), ("С", "s"), ("Т", "t"),
        ("У", "u"), ("Ф", "f"), ("Х", "kh"), ("Ц", "ts"), ("Ч", "ch"), ("Ш", "sh"),
    ],
    # --- East Asian & African ---
    "Hangul Jamo (Korean)": [
        ("ㄱ", "g/k"), ("ㄴ", "n"), ("ㄷ", "d/t"), ("ㄹ", "r/l"), ("ㅁ", "m"), ("ㅂ", "b/p"),
        ("ㅅ", "s"), ("ㅇ", "ng"), ("ㅈ", "j"), ("ㅊ", "ch"), ("ㅋ", "k"), ("ㅌ", "t"),
        ("ㅍ", "p"), ("ㅎ", "h"), ("ㅏ", "a"), ("ㅓ", "eo"), ("ㅗ", "o"), ("ㅜ", "u"),
        ("ㅡ", "eu"), ("ㅣ", "i"),
    ],
    "Ge'ez / Ethiopic": [
        ("ሀ", "ha"), ("ለ", "la"), ("ሐ", "ḥa"), ("መ", "ma"), ("ሠ", "śa"), ("ረ", "ra"),
        ("ሰ", "sa"), ("ቀ", "qa"), ("በ", "ba"), ("ተ", "ta"), ("ነ", "na"), ("አ", "ʾa"),
        ("ከ", "ka"), ("ወ", "wa"), ("ዘ", "za"), ("የ", "ya"), ("ደ", "da"), ("ገ", "ga"),
        ("ጠ", "ṭa"), ("ፈ", "fa"), ("ፐ", "pa"),
    ],
}

SCRIPT_DIRECTIONS = {
    "Hebrew (Phoenician / Aramaic proxy, RTL)": "rtl",
    "Arabic (Nabataean / Kufic proxy, RTL)": "rtl",
}

_FONT_CANDIDATES_INDIC = [
    r"C:\Windows\Fonts\Nirmala.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Nirmala.ttc",
]

_FONT_CANDIDATES_GLOBAL = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\seguisym.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\Nirmala.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]


def _load_first_font(paths, size=42):
    for path in paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return None


def find_font_for_script(script_name, size=42):
    """Locate a TrueType font that can render glyphs for the given script."""
    indic_keys = ("Kannada", "Malayalam", "Tamil", "Devanagari", "Telugu", "Sinhala", "Thai")
    if any(k in script_name for k in indic_keys):
        font = _load_first_font(_FONT_CANDIDATES_INDIC + _FONT_CANDIDATES_GLOBAL, size=size)
    else:
        font = _load_first_font(_FONT_CANDIDATES_GLOBAL + _FONT_CANDIDATES_INDIC, size=size)
    return font


def render_char(ch, font, canvas=64):
    """Render a single Unicode character as a tight binary uint8 crop (white ink on black)."""
    img = Image.new("L", (canvas, canvas), 0)
    draw = ImageDraw.Draw(img)
    draw.text((canvas // 2, canvas // 2), ch, fill=255, font=font, anchor="mm")
    arr = np.array(img, dtype=np.uint8)
    ys, xs = np.nonzero(arr > 40)
    if len(ys) == 0:
        return None
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    # Filter out tofu / missing-glyph rectangles if tiny or solid box
    crop = (arr[y0:y1, x0:x1] > 40).astype(np.uint8) * 255
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    return crop


def build_reference_bank(script_name):
    """Return list of dicts {char, translit, crop, feat} for a reference script."""
    font = find_font_for_script(script_name, size=44)
    if font is None:
        return []
    inv = SCRIPT_INVENTORIES.get(script_name, [])
    items = []
    crops = []
    for ch, tr in inv:
        c = render_char(ch, font)
        if c is not None:
            items.append({"char": ch, "translit": tr, "crop": c})
            crops.append(c)
    if not crops:
        return []
    F = features(crops)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    for it, f in zip(items, F):
        it["feat"] = f
    return items


def propose_candidate_readings(glyphs, ids, script_name, top_k=3):
    """Match each discovered sign cluster against a reference script inventory.

    Returns a list of dicts sorted by cluster frequency:
      {cluster_id, count, medoid_crop, candidates: [{char, translit, score, ref_crop}]}
    """
    bank = build_reference_bank(script_name)
    if not bank:
        return []
    R = np.stack([b["feat"] for b in bank])

    unique_ids = sorted(set(ids), key=lambda c: -int(np.sum(np.asarray(ids) == c)))
    results = []
    for cid in unique_ids:
        members = [g["crop"] for g, i in zip(glyphs, ids) if i == cid]
        if not members:
            continue
        normed = np.stack([normalize_crop(m).astype(np.float32) for m in members])
        mean_img = normed.mean(axis=0)
        dists = np.mean((normed - mean_img[None, :, :]) ** 2, axis=(1, 2))
        medoid = members[int(np.argmin(dists))]

        qf = features([medoid])[0]
        qf = qf / (np.linalg.norm(qf) + 1e-9)
        sims = R @ qf
        top_idx = np.argsort(-sims)[:top_k]
        cands = [
            {
                "char": bank[j]["char"],
                "translit": bank[j]["translit"],
                "score": float(sims[j]),
                "ref_crop": bank[j]["crop"],
            }
            for j in top_idx
        ]
        results.append(
            {
                "cluster_id": int(cid),
                "count": len(members),
                "medoid_crop": medoid,
                "candidates": cands,
            }
        )
    return results


def make_script_sample(script_name="Kannada (Old Kannada proxy)", n_lines=12, line_len=14, damage=0.35, seed=7):
    """Generate a realistic degraded manuscript/inscription sample for any supported global script."""
    font = find_font_for_script(script_name, size=38)
    inv = SCRIPT_INVENTORIES.get(script_name, SCRIPT_INVENTORIES["Kannada (Old Kannada proxy)"])
    if font is None:
        from .synth import make_manuscript
        img, _, _ = make_manuscript(n_signs=18, n_lines=n_lines, line_len=line_len, damage=damage, seed=seed)
        return img

    rng = np.random.default_rng(seed)
    n_signs = min(len(inv), 20)
    inv = inv[:n_signs]
    T = rng.dirichlet(np.ones(n_signs) * 0.2, size=n_signs)
    terminal = rng.choice(n_signs, size=2, replace=False)
    is_rtl = SCRIPT_DIRECTIONS.get(script_name, "ltr") == "rtl"

    cell_w, cell_h = 48, 56
    H = n_lines * (cell_h + 18) + 30
    W = line_len * (cell_w + 8) + 40
    ink = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(ink)

    for li in range(n_lines):
        s = [int(rng.integers(n_signs))]
        while len(s) < line_len - 1:
            nxt = int(rng.choice(n_signs, p=T[s[-1]]))
            if nxt in terminal:
                nxt = int(rng.choice([i for i in range(n_signs) if i not in terminal]))
            s.append(nxt)
        s.append(int(rng.choice(terminal)))
        if is_rtl:
            s = list(reversed(s))
        y = 20 + li * (cell_h + 18) + cell_h // 2
        x = 30
        for idx in s:
            ch = inv[idx][0]
            jx = int(rng.integers(-2, 3))
            jy = int(rng.integers(-2, 3))
            draw.text((x + cell_w // 2 + jx, y + jy), ch, fill=255, font=font, anchor="mm")
            x += cell_w + 8

    arr = np.array(ink, dtype=np.uint8)
    ang = float(rng.uniform(-2.5, 2.5))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
    arr = cv2.warpAffine(arr, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    return degrade(arr, rng, damage)


# Backward-compatible alias
make_indic_palm_leaf = make_script_sample
