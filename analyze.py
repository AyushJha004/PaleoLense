"""PaleoLens CLI for running degraded-script analysis on real manuscript/seal images.

Example:
    python analyze.py path/to/inscription.jpg --script "Greek (Epigraphic / Linear B & Cypriot comparison)" --contrastive --lm
"""
import argparse
import json
import os
import cv2
from glyphdecode.pipeline import run, contact_sheet


def main():
    p = argparse.ArgumentParser(description="PaleoLens: analyze a manuscript, inscription, or seal image.")
    p.add_argument("image", help="Path to input image")
    p.add_argument("--out", default="out", help="Output directory (default: out)")
    p.add_argument("--k", type=int, default=None, help="Fixed cluster count (default: auto silhouette)")
    p.add_argument("--direction", choices=["ltr", "rtl", "boustrophedon"], default="ltr", help="Reading direction")
    p.add_argument("--contrastive", action="store_true", help="Use PyTorch SimCLR contrastive CNN encoder")
    p.add_argument("--lm", action="store_true", help="Train small PyTorch sequence LM")
    p.add_argument("--script", default=None, help="Reference script for candidate readings")
    p.add_argument("--no-real-scan", action="store_true", help="Disable real-scan deskew/line-profile/merging")
    args = p.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    real = not args.no_real_scan
    res = run(
        img,
        k=args.k,
        embed_mode="contrastive" if args.contrastive else "hog",
        real_scan=real,
        deskew_img=real,
        use_line_profiles=real,
        merge_components=real,
        train_lm=args.lm,
        reference_script=args.script,
        reading_direction=args.direction,
    )

    os.makedirs(args.out, exist_ok=True)
    if res["glyphs"]:
        contact_sheet(res["glyphs"], res["ids"], os.path.join(args.out, "clusters.png"))

    s = res["stats"]
    report = {
        "image": args.image,
        "n_glyphs": len(res["glyphs"]),
        "k": res["k"],
        "skew_angle": res["skew_angle"],
        "n_lines": len(res["lines"]),
        "H_cond": s["H_cond"],
        "H_cond_shuffled": s["H_cond_shuffled"],
        "lm_ppl": s["lm_ppl"],
        "lm_ppl_shuffled": s["lm_ppl_shuffled"],
        "marker_candidates": s["marker_candidates"],
        "top_pmi": [(list(k), v) for k, v in s["top_pmi"]],
        "candidates": [
            {
                "cluster_id": c["cluster_id"],
                "count": c["count"],
                "top_matches": [
                    {"char": m["char"], "translit": m["translit"], "score": m["score"]}
                    for m in c["candidates"]
                ],
            }
            for c in res["candidates"]
        ],
    }
    report_path = os.path.join(args.out, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Segmented {report['n_glyphs']} glyphs across {report['n_lines']} lines (k={report['k']}, skew={report['skew_angle']:.1f} deg)")
    print(f"H(next|prev)={s['H_cond']:.2f} bits vs shuffled={s['H_cond_shuffled']:.2f} bits")
    if s["lm_ppl"] is not None:
        print(f"TinySignLM perplexity={s['lm_ppl']:.2f} vs shuffled={s['lm_ppl_shuffled']:.2f}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
