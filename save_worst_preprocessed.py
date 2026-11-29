"""Save the worst preprocessed images as side-by-side comparisons (original | preprocessed).

  python save_worst_preprocessed.py                      # auto: see below
  python save_worst_preprocessed.py --by change --n 30
  python save_worst_preprocessed.py --by clahe
  python save_worst_preprocessed.py --with-no-clahe      # adds a third panel: the image before CLAHE

"Worst" = most altered, i.e. where preprocessing could have done the most damage:
  auto    'hair' if a current hair log or hair masks exist, otherwise 'change'   (default)
  hair    largest share of pixels removed as hair. Taken from reports/preprocessing_log.csv (old
          run_preprocessing.py) or from hair_masks_v2/ (preprocessing_v2.py --save-masks)
  change  largest mean pixel difference between the original and the image before CLAHE
          (hair removal, shading correction and median filter together). Works with any preprocessing.
  clahe   largest mean pixel difference between the pre-CLAHE and the final image (strongest contrast boost)

Output (the folder's old worst_*.png files are replaced on every run):
  reports/worst_preprocessed/worst_<rank>_<ISIC_id>.png
  reports/worst_preprocessed/worst_list.csv
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import IMAGE_EXTENSIONS, OUT_DIR, OUT_NO_CLAHE_DIR, RAW_DIR, REPORTS_DIR

LOG_PATH = REPORTS_DIR / "preprocessing_log.csv"
MASK_DIR = OUT_DIR.parent / "hair_masks_v2"      # written by preprocessing_v2.py --save-masks
OUT_FOLDER = REPORTS_DIR / "worst_preprocessed"
PANEL_H = 520      # height of every panel in the saved image (pixels)
HEADER_H = 34


def read_small(path):
    """Fast, reduced-size read (1/4 size) used only for scoring."""
    return cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)


def mean_abs_diff(a, b):
    if a is None or b is None:
        return np.nan
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(a, b).mean())


def newest_mtime(folder):
    return max((e.stat().st_mtime for e in os.scandir(folder) if e.is_file()), default=0.0)


def hair_scores(stems):
    """(DataFrame[image, score] or None, description, reliable). Share of pixels removed as hair."""
    if MASK_DIR.exists():
        rows = []
        for s in tqdm(stems, desc="reading hair masks"):
            m = cv2.imread(str(MASK_DIR / f"{s}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if m is not None:
                rows.append({"image": s, "score": float((m > 127).mean())})
        if rows:
            coverage = len(rows) / len(stems)
            return pd.DataFrame(rows), f"hair masks in {MASK_DIR.name}/ ({len(rows)} of {len(stems)} images)", coverage >= 0.95
    if LOG_PATH.exists():
        log = pd.read_csv(LOG_PATH)
        log = log[(log["status"] == "ok") & log["image"].isin(stems)]
        df = log[["image", "hair_fraction"]].rename(columns={"hair_fraction": "score"})
        current = LOG_PATH.stat().st_mtime >= newest_mtime(OUT_DIR) - 60
        return df, f"{LOG_PATH.name} ({'current' if current else 'OLDER than the preprocessed images'})", current
    return None, "", False


def change_scores(stems, raw, by):
    rows = []
    for s in tqdm(stems, desc=f"scoring ({by})"):
        orig = read_small(raw[s])
        noclahe = read_small(OUT_NO_CLAHE_DIR / f"{s}.png")
        final = read_small(OUT_DIR / f"{s}.png")
        score = mean_abs_diff(orig, noclahe) if by == "change" else mean_abs_diff(noclahe, final)
        rows.append({"image": s, "score": score})
    return pd.DataFrame(rows)


def rank_images(by, stems, raw):
    """(DataFrame [image, score] sorted from worst to best, the criterion actually used)."""
    if by in ("auto", "hair"):
        df, source, reliable = hair_scores(stems)
        if df is not None and (reliable or by == "hair"):
            print(f"Ranking by hair share, from {source}")
            if not reliable:
                print("  WARNING: this hair information may not belong to the current preprocessed images")
            return df.dropna().sort_values("score", ascending=False).reset_index(drop=True), "hair"
        if by == "hair":
            raise SystemExit(f"No hair information found. Looked for {MASK_DIR} (preprocessing_v2.py --save-masks) and "
                             f"{LOG_PATH} (old run_preprocessing.py). Use --by change instead.")
        why = f"{source} is not current" if df is not None else "no hair log or hair masks found"
        print(f"auto: {why}, so ranking by 'change' (original vs image before CLAHE)")
        by = "change"
    df = change_scores(stems, raw, by)
    return df.dropna().sort_values("score", ascending=False).reset_index(drop=True), by


def panel(img, title):
    """Scale to PANEL_H and add a white header bar with a title."""
    s = PANEL_H / img.shape[0]
    img = cv2.resize(img, (max(1, round(img.shape[1] * s)), PANEL_H), interpolation=cv2.INTER_AREA)
    bar = np.full((HEADER_H, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="how many images to save")
    ap.add_argument("--by", choices=["auto", "hair", "change", "clahe"], default="auto")
    ap.add_argument("--with-no-clahe", action="store_true", help="add a third panel (the image before CLAHE)")
    args = ap.parse_args()

    raw = {p.stem: p for p in RAW_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    stems = sorted(p.stem for p in OUT_DIR.glob("*.png") if p.stem in raw and (OUT_NO_CLAHE_DIR / p.name).exists())
    assert stems, "No image found in Images/, preprocessed/ and preprocessed_no_clahe/ at the same time"
    print(f"Images with original and preprocessed versions: {len(stems)}")

    ranked, used = rank_images(args.by, stems, raw)
    ranked = ranked.head(args.n)
    assert len(ranked), "nothing to rank"
    OUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for old in OUT_FOLDER.glob("worst_*.png"):
        old.unlink()

    unit = {"hair": "% of pixels removed as hair", "change": "mean pixel change before CLAHE: hair removal, shading, median",
            "clahe": "mean pixel change from CLAHE"}[used]
    saved = []
    for rank, row in enumerate(ranked.itertuples(index=False), start=1):
        s = row.image
        orig = cv2.imread(str(raw[s]), cv2.IMREAD_COLOR)
        final = cv2.imread(str(OUT_DIR / f"{s}.png"), cv2.IMREAD_COLOR)
        noclahe = cv2.imread(str(OUT_NO_CLAHE_DIR / f"{s}.png"), cv2.IMREAD_COLOR)
        if orig is None or final is None or noclahe is None:
            print(f"  skipped {s}: could not read one of the images")
            continue
        score_txt = f"{100 * row.score:.1f}%" if used == "hair" else f"{row.score:.1f}"
        panels = [panel(orig, f"#{rank} {s} | ORIGINAL"),
                  panel(final, f"PREPROCESSED | {used}: {score_txt}")]
        if args.with_no_clahe:
            panels.insert(1, panel(noclahe, "before CLAHE"))
        gap = np.full((panels[0].shape[0], 8, 3), 255, np.uint8)
        row_img = panels[0]
        for p in panels[1:]:
            row_img = np.hstack([row_img, gap, p])
        out_path = OUT_FOLDER / f"worst_{rank:02d}_{s}.png"
        if cv2.imwrite(str(out_path), row_img):
            saved.append({"rank": rank, "image": s, "score": round(float(row.score), 5), "ranked_by": used})

    pd.DataFrame(saved).to_csv(OUT_FOLDER / "worst_list.csv", index=False)
    print(f"Saved {len(saved)} comparison images to {OUT_FOLDER}")
    print(f"Ranked by '{used}' ({unit}); worst first:")
    print(pd.DataFrame(saved).head(10).to_string(index=False))


if __name__ == "__main__":
    main()