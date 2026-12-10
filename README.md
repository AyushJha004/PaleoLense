# PaleoLens (`glyphdecode`)

**PaleoLens** is an interactive paleography and degraded-script analysis workbench. It takes photos or scans of ancient, worn, or damaged writing—such as **palm-leaf manuscripts** (Grantha, Old Kannada, Tigalari), **stone/copper inscriptions**, **clay tablets**, or **seals**—and helps researchers segment glyphs, group recurring signs, uncover structural patterns, and test ranked reading hypotheses.

## Screenshots

### 1. Manuscript & Segmentation (Sign Highlighting)
![PaleoLens Manuscript & Segmentation](Screenshot%202026-12-10%20234723.png)

### 2. Sign Inventory & Inspector
![PaleoLens Sign Inventory & Inspector](Screenshot%202026-12-10%20234737.png)

### 3. Pattern Analysis & Sequence LM
![PaleoLens Pattern Analysis & Sequence LM](Screenshot%202026-12-10%20234753.png)

### 4. Indic Palm-Leaf Binarization & Line Segmentation
![Indic Palm-Leaf Segmentation and Mask](Screenshot%202026-12-10%20232022.png)

## What It Does

1. **Preprocess & Deskew** (`glyphdecode/segment.py`)
   - Normalizes uneven palm-leaf or stone illumination (`normalize_background`).
   - Automatically estimates and corrects text-line tilt (`deskew`).
   - Segments lines using horizontal projection profiles and merges broken strokes or Indic diacritics into unified glyph bounding boxes.
   - Orders glyphs according to the script's reading direction: **Left-to-Right (LTR)**, **Right-to-Left (RTL)**, or **Boustrophedon** (alternating).

2. **Sign Grouping / Clustering** (`glyphdecode/embed.py`, `glyphdecode/embed_contrastive.py`, `glyphdecode/cluster.py`)
   - Extracts visual representations using either **HOG + PCA** (fast CPU baseline) or a **PyTorch SimCLR Contrastive CNN** trained directly on the segmented glyph crops so faded, cracked, or slightly rotated variants of the same sign cluster together.
   - Clusters instances via Ward agglomerative clustering, automatically selecting the sign inventory size $k$ by silhouette score (or using a scholar-specified $k$).

3. **Pattern Analysis & Small Sequence Language Model** (`glyphdecode/sequence.py`)
   - Computes **sign frequency**, **line-initial / line-final positional distributions**, **line-final grammatical marker candidates**, **PMI sign pairs**, and **recurring trigrams**.
   - Measures **bigram conditional entropy** $H(\text{next} \mid \text{prev})$ against a shuffled baseline to verify genuine sequential structure.
   - Trains **TinySignLM** (a lightweight PyTorch GRU over discovered sign IDs) to compute sequence perplexity vs. a shuffled baseline and **predict missing/damaged signs** from surrounding context.

4. **Candidate Readings for Partly Known Scripts** (`glyphdecode/reference.py`)
   - **Unknown / Undeciphered mode** (e.g., Indus seals, Linear A): proposes **sign groupings and structural statistics only**—no fabricated meanings or translations.
   - **Partly Known mode**: compares each cluster's medoid glyph against **14 global reference script inventories** (Old Kannada / Halegannada, Grantha / Tigalari, Tamil, Devanagari, Telugu, Sinhala, Thai, Greek, Latin / Old Italic, Hebrew / Phoenician, Arabic / Kufic, Cyrillic, Hangul Jamo, and Ge'ez) and outputs **ranked visual hypotheses** with similarity scores for a scholar to verify.

## What It Won't Do
- **It will not "translate" an undeciphered script.** Without a bilingual key or sufficient parallel text, no model can recover meanings. PaleoLens outputs **ranked visual and statistical hypotheses** for human scholars to inspect.

## Quickstart

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the interactive **PaleoLens** Streamlit workbench:

```bash
streamlit run app.py
```

Run the CLI on a real manuscript, inscription, or seal image:

```bash
python analyze.py path/to/palm_leaf.jpg --script "Kannada (Old Kannada proxy)" --contrastive --lm
```

For right-to-left scripts (e.g., Phoenician/Aramaic/Arabic):

```bash
python analyze.py path/to/inscription.jpg --direction rtl --lm --script "Hebrew (Phoenician / Aramaic proxy, RTL)"
```

Run the synthetic benchmark (with ground-truth ARI / NMI / marker recovery):

```bash
python run_demo.py 0.4        # arg = damage level 0..1
```

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | **PaleoLens** Streamlit workbench (scan upload, cluster highlighting, sign inspector, transition heatmap, TinySignLM predictor, candidate readings) |
| `analyze.py` | Batch/single-image CLI (`out/clusters.png` + `out/report.json`) |
| `run_demo.py` | Synthetic degraded-manuscript benchmark with ground-truth evaluation |
| `glyphdecode/segment.py` | Illumination normalization, deskewing, line-profile segmentation, component merging, LTR/RTL/boustrophedon ordering |
| `glyphdecode/embed.py` | HOG + downsampled pixel features → PCA |
| `glyphdecode/embed_contrastive.py` | SimCLR contrastive CNN encoder (PyTorch) |
| `glyphdecode/cluster.py` | Ward agglomerative clustering with silhouette-based $k$ selection |
| `glyphdecode/sequence.py` | Entropy, PMI, trigrams, positional markers, and `TinySignLM` (PyTorch GRU) |
| `glyphdecode/reference.py` | Global reference script inventories, visual matcher, and degraded script sample generator |
| `glyphdecode/synth.py` | Synthetic alphabet + bigram language + palm-leaf damage generator |
