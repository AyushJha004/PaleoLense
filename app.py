"""PaleoLens — Interactive Workbench for Ancient & Damaged Script Analysis."""
import json
import numpy as np
import cv2
import pandas as pd
import altair as alt
from PIL import Image
import streamlit as st

from glyphdecode.pipeline import run
from glyphdecode.embed import normalize_crop
from glyphdecode.synth import make_manuscript
from glyphdecode.reference import SCRIPT_INVENTORIES, SCRIPT_DIRECTIONS, make_script_sample
from glyphdecode.sequence import predict_next

st.set_page_config(
    page_title="PaleoLens — Ancient & Damaged Script Workbench",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-compatible CSS for scholarly cards and badges
st.markdown(
    """
    <style>
    .paleo-header {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border: 1px solid rgba(180, 145, 90, 0.35);
        background: linear-gradient(135deg, rgba(180, 145, 90, 0.10), rgba(120, 95, 60, 0.04));
        margin-bottom: 1rem;
    }
    .paleo-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(180, 145, 90, 0.45);
        background: rgba(180, 145, 90, 0.14);
        margin-right: 0.4rem;
    }
    .sign-card {
        padding: 0.65rem 0.8rem;
        border-radius: 8px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.04);
        margin-bottom: 0.5rem;
    }
    .block-container {
        padding-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Controls ---
st.sidebar.title("🏛️ PaleoLens")
st.sidebar.caption("Degraded-script paleography workbench")

st.sidebar.header("1. Manuscript / Seal Input")
source = st.sidebar.radio(
    "Input source",
    [
        "Upload photo / scan",
        "Demo: Global historical script",
        "Demo: Undeciphered synthetic script",
    ],
)

img_rgb = None
default_dir = "ltr"
if source == "Upload photo / scan":
    uploaded = st.sidebar.file_uploader(
        "Upload image (PNG, JPG, TIFF, BMP)",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    )
    if uploaded is not None:
        pil = Image.open(uploaded).convert("RGB")
        img_rgb = np.array(pil)
elif source == "Demo: Global historical script":
    demo_script = st.sidebar.selectbox("Simulated script", list(SCRIPT_INVENTORIES.keys()))
    default_dir = SCRIPT_DIRECTIONS.get(demo_script, "ltr")
    damage = st.sidebar.slider("Simulated damage", 0.0, 0.9, 0.35, 0.05)
    seed = st.sidebar.number_input("Random seed", 0, 999, 7)
    gray = make_script_sample(script_name=demo_script, damage=damage, seed=int(seed))
    img_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
else:
    damage = st.sidebar.slider("Simulated damage", 0.0, 1.0, 0.4, 0.05)
    seed = st.sidebar.number_input("Random seed", 0, 999, 1)
    gray, _, _ = make_manuscript(n_signs=20, n_lines=24, line_len=11, damage=damage, seed=int(seed))
    img_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

st.sidebar.header("2. Script Knowledge Mode")
mode = st.sidebar.radio(
    "Analysis mode",
    [
        "Unknown / Undeciphered (structure only)",
        "Partly Known Script (candidate readings)",
    ],
    index=1 if "Global historical" in source else 0,
)
ref_script = None
if mode.startswith("Partly Known"):
    ref_script = st.sidebar.selectbox(
        "Compare against reference script",
        list(SCRIPT_INVENTORIES.keys()),
    )
    if source == "Upload photo / scan":
        default_dir = SCRIPT_DIRECTIONS.get(ref_script, "ltr")

dir_options = ["ltr", "rtl", "boustrophedon"]
dir_labels = {
    "ltr": "Left → Right (Indic, Greek, Latin...)",
    "rtl": "Right → Left (Phoenician, Arabic, Indus...)",
    "boustrophedon": "Boustrophedon (alternating)",
}
reading_direction = st.sidebar.selectbox(
    "Reading direction",
    dir_options,
    index=dir_options.index(default_dir),
    format_func=lambda d: dir_labels[d],
)

with st.sidebar.expander("⚙️ Preprocessing & Model Settings", expanded=False):
    is_real = source != "Demo: Undeciphered synthetic script"
    real_scan = st.checkbox("Illumination normalization", value=is_real)
    deskew_img = st.checkbox("Auto-deskew text lines", value=is_real)
    use_line_profiles = st.checkbox("Line-profile segmentation", value=is_real)
    merge_components = st.checkbox("Merge broken strokes / diacritics", value=is_real)

    embed_choice = st.selectbox(
        "Glyph embedding",
        ["HOG + PCA (fast CPU)", "Contrastive CNN (SimCLR, PyTorch)"],
    )
    embed_mode = "contrastive" if "Contrastive" in embed_choice else "hog"
    contrastive_epochs = 20
    if embed_mode == "contrastive":
        contrastive_epochs = st.slider("Contrastive epochs", 5, 60, 20, 5)

    auto_k = st.checkbox("Auto-pick cluster count k (silhouette)", value=True)
    manual_k = None if auto_k else st.slider("Number of sign clusters k", 4, 60, 20)
    train_lm = st.checkbox("Train small sequence LM (PyTorch GRU)", value=True)
    min_area = st.slider("Min glyph area (px)", 30, 500, 100, 10)
    max_area = st.slider("Max glyph area (px)", 1000, 20000, 6000, 500)

# --- Header ---
mode_badge = (
    f"Comparative Mode · {ref_script}" if ref_script else "Undeciphered Mode · Structure & Grouping Only"
)
st.markdown(
    f"""
    <div class="paleo-header">
        <h2 style="margin:0 0 0.25rem 0;">PaleoLens — Ancient & Damaged Script Workbench</h2>
        <div>
            <span class="paleo-badge">{mode_badge}</span>
            <span class="paleo-badge">Direction: {reading_direction.upper()}</span>
            <span class="paleo-badge">Encoder: {"SimCLR CNN" if embed_mode == "contrastive" else "HOG + PCA"}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if img_rgb is None:
    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.info("**1. Segment**\n\nDeskews scans, normalizes palm-leaf/stone lighting, and isolates worn glyphs.")
    col_info2.info("**2. Cluster & Analyze**\n\nGroups visually similar marks and measures entropy, PMI pairs, and sequence LM perplexity.")
    col_info3.info("**3. Hypothesize**\n\nFor partly known scripts, ranks visual matches against 14 global reference scripts.")
    st.stop()

with st.spinner("Running segmentation, clustering, and sequence analysis..."):
    res = run(
        img_rgb,
        k=manual_k,
        embed_mode=embed_mode,
        real_scan=real_scan,
        deskew_img=deskew_img,
        use_line_profiles=use_line_profiles,
        merge_components=merge_components,
        min_area=min_area,
        max_area=max_area,
        train_lm=train_lm,
        reference_script=ref_script,
        contrastive_epochs=contrastive_epochs,
        reading_direction=reading_direction,
    )

glyphs, ids, stats = res["glyphs"], res["ids"], res["stats"]

if len(glyphs) < 3:
    st.warning(
        f"Only {len(glyphs)} glyph(s) detected. Open **Preprocessing & Model Settings** in the sidebar to lower *Min glyph area* or toggle *Line-profile segmentation*."
    )
    st.image(res["binary"], caption="Preprocessed binary mask", use_container_width=True)
    st.stop()

# --- Top KPI Strip ---
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Segmented glyphs", len(glyphs))
m2.metric("Sign clusters (k)", res["k"])
m3.metric("Text lines", len(res["lines"]))
m4.metric("Skew corrected", f"{res['skew_angle']:.1f}°")
m5.metric(
    "H(next | prev)",
    f"{stats['H_cond']:.2f} bits",
    delta=f"{stats['H_cond'] - stats['H_cond_shuffled']:.2f} vs shuffled",
    delta_color="inverse",
)

# Helper: cluster palette
rng_col = np.random.default_rng(42)
palette = {int(c): tuple(int(x) for x in rng_col.integers(45, 225, size=3)) for c in set(ids)}
freq_sorted_ids = sorted({int(c) for c in ids}, key=lambda c: -int(np.sum(ids == c)))

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 1. Manuscript & Segmentation",
    "🧩 2. Sign Inventory & Inspector",
    "📊 3. Pattern Analysis & Sequence LM",
    "📜 4. Candidate Readings",
])

# --- Tab 1: Manuscript & Segmentation ---
with tab1:
    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    highlight_options = ["All clusters"] + [f"Sign {c} ({int(np.sum(ids == c))}×)" for c in freq_sorted_ids]
    chosen_hl = ctrl1.selectbox("Highlight specific sign on manuscript", highlight_options)
    hl_cid = None if chosen_hl == "All clusters" else int(chosen_hl.split()[1])

    label_mode = ctrl2.radio(
        "Box annotation",
        ["Cluster ID (Sign #)", "Reading order (# in line)", "Boxes only"],
        horizontal=True,
    )
    view_mask = ctrl3.checkbox("Show binary mask", value=False)

    if view_mask:
        st.image(res["binary"], caption="Preprocessed binary mask (white ink on black)", use_container_width=True)
    else:
        vis = cv2.cvtColor(res["processed_gray"], cv2.COLOR_GRAY2RGB)
        for g, cid in zip(glyphs, ids):
            cid_int = int(cid)
            if hl_cid is not None and cid_int != hl_cid:
                continue
            x, y, w, h = g["bbox"]
            col = (220, 50, 47) if hl_cid is not None else palette[cid_int]
            thick = 3 if hl_cid is not None else 2
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, thick)
            if label_mode == "Cluster ID (Sign #)":
                lbl = str(cid_int)
            elif label_mode == "Reading order (# in line)":
                lbl = f"L{g['line']+1}:{g['pos']+1}"
            else:
                lbl = ""
            if lbl:
                cv2.putText(vis, lbl, (x, max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        st.image(
            vis,
            caption=f"Annotated manuscript ({len(glyphs)} glyphs · {len(res['lines'])} lines · {reading_direction.upper()})",
            use_container_width=True,
        )

# --- Tab 2: Sign Inventory & Inspector ---
with tab2:
    col_inv, col_insp = st.columns([3, 2], gap="large")
    with col_inv:
        st.subheader(f"Discovered Sign Inventory ({len(freq_sorted_ids)} clusters)")
        st.caption("Top clusters sorted by corpus frequency. Select any sign on the right to inspect all occurrences.")
        n_cols = 4
        for row_start in range(0, min(len(freq_sorted_ids), 24), n_cols):
            cols = st.columns(n_cols)
            for j, cid in enumerate(freq_sorted_ids[row_start : row_start + n_cols]):
                members = [g for g, i in zip(glyphs, ids) if int(i) == cid]
                pct = 100.0 * len(members) / len(glyphs)
                with cols[j]:
                    st.markdown(f"<div class='sign-card'><b>Sign {cid}</b> · {len(members)}× ({pct:.1f}%)</div>", unsafe_allow_html=True)
                    st.image(255 - normalize_crop(members[0]["crop"]), width=56)

    with col_insp:
        st.subheader("Sign Inspector")
        insp_cid = st.selectbox(
            "Select sign cluster",
            freq_sorted_ids,
            format_func=lambda c: f"Sign {c} ({int(np.sum(ids == c))} occurrences)",
        )
        members = [g for g, i in zip(glyphs, ids) if int(i) == insp_cid]
        init_cnt = sum(1 for l in res["lines"] if l and l[0] == insp_cid)
        final_cnt = sum(1 for l in res["lines"] if l and l[-1] == insp_cid)
        st.write(f"- **Occurrences:** {len(members)} ({100.0 * len(members) / len(glyphs):.1f}% of tokens)")
        st.write(f"- **Line-initial:** {init_cnt}× | **Line-final:** {final_cnt}×")

        # Neighboring signs
        prev_c, next_c = {}, {}
        for l in res["lines"]:
            for idx, s in enumerate(l):
                if s == insp_cid:
                    if idx > 0:
                        prev_c[l[idx - 1]] = prev_c.get(l[idx - 1], 0) + 1
                    if idx + 1 < len(l):
                        next_c[l[idx + 1]] = next_c.get(l[idx + 1], 0) + 1
        top_prev = sorted(prev_c.items(), key=lambda kv: -kv[1])[:3]
        top_next = sorted(next_c.items(), key=lambda kv: -kv[1])[:3]
        st.write("- **Preceded by:**", ", ".join(f"Sign {k} ({v}×)" for k, v in top_prev) or "—")
        st.write("- **Followed by:**", ", ".join(f"Sign {k} ({v}×)" for k, v in top_next) or "—")

        st.markdown("**All segmented instances (up to 24):**")
        grid_cols = st.columns(6)
        for idx, m in enumerate(members[:24]):
            grid_cols[idx % 6].image(255 - normalize_crop(m["crop"]), width=42)

# --- Tab 3: Pattern Analysis & Sequence LM ---
with tab3:
    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        st.subheader("Sign Frequency Distribution")
        freq_df = pd.DataFrame(
            [{"Sign": f"S{s}", "Count": c} for s, c in stats["freq"][:20]]
        )
        if not freq_df.empty:
            chart = (
                alt.Chart(freq_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#b4915a")
                .encode(
                    x=alt.X("Sign:N", sort="-y", title="Sign Cluster"),
                    y=alt.Y("Count:Q", title="Occurrences"),
                    tooltip=["Sign", "Count"],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, use_container_width=True)

        st.subheader("Positional Roles & Markers")
        st.write("**Top line-initial signs:**", ", ".join(f"Sign {s} ({c}×)" for s, c in stats["top_initial"]) or "—")
        st.write("**Top line-final signs:**", ", ".join(f"Sign {s} ({c}×)" for s, c in stats["top_final"]) or "—")
        if stats["marker_candidates"]:
            st.success(f"Line-final marker candidates (>4× chance): {stats['marker_candidates']}")
        else:
            st.info("No strong line-final grammatical marker detected (>4× chance).")

    with col_r:
        st.subheader("Sequential Structure & TinySignLM")
        st.write(
            f"- Bigram conditional entropy: **{stats['H_cond']:.3f} bits** "
            f"(shuffled baseline: **{stats['H_cond_shuffled']:.3f} bits**)"
        )
        if stats["lm_ppl"] is not None:
            st.write(
                f"- TinySignLM perplexity: **{stats['lm_ppl']:.2f}** "
                f"(shuffled baseline: **{stats['lm_ppl_shuffled']:.2f}**)"
            )

        # Bigram transition heatmap for top 10 signs
        top_signs = [s for s, _ in stats["freq"][:10]]
        if len(top_signs) >= 2:
            counts = {(a, b): 0 for a in top_signs for b in top_signs}
            for l in res["lines"]:
                for a, b in zip(l, l[1:]):
                    if (a, b) in counts:
                        counts[(a, b)] += 1
            heat_df = pd.DataFrame(
                [{"From": f"S{a}", "To": f"S{b}", "Count": cnt} for (a, b), cnt in counts.items()]
            )
            heat = (
                alt.Chart(heat_df)
                .mark_rect()
                .encode(
                    x=alt.X("To:N", title="Next Sign"),
                    y=alt.Y("From:N", title="Current Sign"),
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme="goldorange")),
                    tooltip=["From", "To", "Count"],
                )
                .properties(height=240, title="Bigram Transition Matrix (Top 10 Signs)")
            )
            st.altair_chart(heat, use_container_width=True)

        if stats["top_pmi"]:
            with st.expander("Top PMI Sign Pairs & Trigrams", expanded=False):
                for (a, b), score in stats["top_pmi"]:
                    st.write(f"`Sign {a} → Sign {b}` (PMI = {score:.2f})")
                if stats["top_trigrams"]:
                    st.markdown("**Recurring 3-sign sequences:**")
                    for tri, cnt in stats["top_trigrams"][:5]:
                        st.write(f"`{tri}` × {cnt}")

    if stats["lm"] is not None and res["lines"]:
        st.divider()
        st.subheader("Line Explorer & Damaged-Sign Predictor (TinySignLM)")
        lc1, lc2 = st.columns([1, 2])
        line_idx = lc1.number_input("Inspect line #", 1, len(res["lines"]), 1) - 1
        chosen_line = res["lines"][line_idx]
        lc1.write("Sequence:", " → ".join(f"S{s}" for s in chosen_line))

        default_prefix = ",".join(str(x) for x in chosen_line[: min(4, len(chosen_line))])
        prefix_str = lc2.text_input("Predict next sign after prefix (comma-separated IDs)", value=default_prefix)
        try:
            prefix = [int(x.strip()) for x in prefix_str.split(",") if x.strip()]
            preds = predict_next(stats["lm"], prefix, top_k=5)
            if preds:
                p_cols = st.columns(len(preds))
                for idx, (s_id, prob) in enumerate(preds):
                    p_cols[idx].metric(f"Sign {s_id}", f"{prob:.1%}")
        except ValueError:
            lc2.error("Enter comma-separated integer sign IDs.")

# --- Tab 4: Candidate Readings ---
with tab4:
    if not ref_script:
        st.info(
            "**Unknown / Undeciphered mode:** No meanings or phonetic readings are proposed. "
            "Without a bilingual key or related deciphered script, only sign groupings and sequence structure are scientifically valid."
        )
    else:
        st.warning(
            f"Ranked visual hypotheses against **{ref_script}**. "
            "These are similarity-based proposals for a scholar to verify — never definitive translations."
        )
        cands = res["candidates"]
        if not cands:
            st.error("No reference font available on this system to render comparison glyphs for this script.")
        else:
            best_map = {item["cluster_id"]: item["candidates"][0] for item in cands if item["candidates"]}
            with st.expander("Experimental Line-by-Line Top-1 Hypothesis Preview (Unverified)", expanded=False):
                for li, ln in enumerate(res["lines"][:12]):
                    glossed = " ".join(
                        f"{best_map[s]['char']}({best_map[s]['translit']})" if s in best_map else f"[S{s}]"
                        for s in ln
                    )
                    st.text(f"L{li+1:02d}: {glossed}")

            for item in cands[:20]:
                st.markdown("---")
                cols = st.columns([1.1, 1, 2, 2, 2])
                cols[0].markdown(f"### Sign {item['cluster_id']}\n`{item['count']}×` in corpus")
                cols[1].image(255 - normalize_crop(item["medoid_crop"]), width=54, caption="Cluster Medoid")
                for idx, cand in enumerate(item["candidates"][:3]):
                    with cols[2 + idx]:
                        sub_a, sub_b = st.columns([1, 2])
                        sub_a.image(255 - normalize_crop(cand["ref_crop"]), width=44)
                        sub_b.markdown(f"**{cand['char']}** `{cand['translit']}`")
                        sub_b.progress(min(1.0, max(0.0, float(cand["score"]))))
                        sub_b.caption(f"Visual sim: {cand['score']:.2f}")

export_data = {
    "app": "PaleoLens",
    "n_glyphs": len(glyphs),
    "k": res["k"],
    "skew_angle": res["skew_angle"],
    "reading_direction": reading_direction,
    "lines": res["lines"],
    "H_cond": stats["H_cond"],
    "H_cond_shuffled": stats["H_cond_shuffled"],
    "lm_ppl": stats["lm_ppl"],
    "marker_candidates": stats["marker_candidates"],
}
st.sidebar.divider()
st.sidebar.download_button(
    "📥 Download Analysis JSON",
    data=json.dumps(export_data, indent=2),
    file_name="paleolens_report.json",
    mime="application/json",
)
