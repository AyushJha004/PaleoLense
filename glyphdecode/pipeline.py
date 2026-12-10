"""End-to-end glyphdecode pipeline: preprocess -> segment -> embed -> cluster -> sequence -> hypotheses."""
import numpy as np
from . import segment as S, embed as E, cluster as C, sequence as Q


def run(
    img,
    k=None,
    embedder=None,
    embed_mode="hog",
    real_scan=False,
    deskew_img=False,
    use_line_profiles=False,
    merge_components=False,
    min_area=120,
    max_area=6000,
    train_lm=False,
    reference_script=None,
    contrastive_epochs=25,
    reading_direction="ltr",
):
    gray = S.to_grayscale(img)
    skew_angle = 0.0
    if deskew_img:
        gray, skew_angle = S.deskew(gray)

    binary = S.binarize(gray, real_scan=real_scan)
    glyphs = S.segment(
        gray,
        min_area=min_area,
        max_area=max_area,
        real_scan=real_scan,
        use_line_profiles=use_line_profiles,
        merge_components=merge_components,
    )
    glyphs = S.reading_order(glyphs, direction=reading_direction)

    if len(glyphs) < 3:
        return dict(
            processed_gray=gray,
            binary=binary,
            skew_angle=skew_angle,
            glyphs=glyphs,
            Z=np.empty((0, 1)),
            ids=np.array([], dtype=int),
            k=0,
            lines=[],
            stats=Q.analyse([]),
            candidates=[],
        )

    crops = [g["crop"] for g in glyphs]
    if embedder is not None:
        Z = embedder(crops)
    elif embed_mode == "contrastive":
        from .embed_contrastive import embed_contrastive
        Z = embed_contrastive(crops, epochs=contrastive_epochs)
    else:
        Z = E.embed(crops)

    max_k = min(40, len(Z) - 1)
    min_k = min(8, max(2, max_k // 2))
    ids, chosen_k = C.cluster(Z, k=k, k_range=(min_k, max_k))
    lines = Q.lines_from(glyphs, ids)
    stats = Q.analyse(lines, train_lm=train_lm)

    candidates = []
    if reference_script:
        from .reference import propose_candidate_readings
        candidates = propose_candidate_readings(glyphs, ids, reference_script)

    return dict(
        processed_gray=gray,
        binary=binary,
        skew_angle=skew_angle,
        glyphs=glyphs,
        Z=Z,
        ids=ids,
        k=chosen_k,
        lines=lines,
        stats=stats,
        candidates=candidates,
    )


def contact_sheet(glyphs, ids, path, per_row=14, max_rows=24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted(set(ids), key=lambda c: -np.sum(ids == c))[:max_rows]
    fig, axes = plt.subplots(len(ks), per_row, figsize=(per_row * 0.6, len(ks) * 0.6))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(ks):
        members = [g for g, i in zip(glyphs, ids) if i == c][:per_row]
        for j in range(per_row):
            ax = axes[r, j]
            ax.axis("off")
            if j < len(members):
                ax.imshow(E.normalize_crop(members[j]["crop"]), cmap="gray_r")
        axes[r, 0].set_title(f"sign {c}", fontsize=6, loc="left")
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()
