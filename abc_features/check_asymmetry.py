"""Step 3 check: A (asymmetry) on a small stratified sample.

Prints per-image results, the A distribution and per-check pass rates by
label, and saves block overlays (green = colour-symmetric pair, red =
asymmetric pair, grey = block whose mirror is not a valid block).

    python check_asymmetry.py                     # 10 benign + 10 malignant
    python check_asymmetry.py --n 25 --seed 1 --figures 4
    python check_asymmetry.py --ids ISIC_0000002
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from abcfeat.asymmetry import AXES, asymmetry
from abcfeat.utils import DEFAULT_METHOD, OUTPUT_DIR, PARAMS, load_lesion, sample_ids


def draw_blocks(isic_id, d, res, out_dir):
    dbg = res["_debug"]
    a = dbg["aligned"]
    ys, xs = np.nonzero(a["mask_rot"])
    pad = 25
    y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
    x0, x1 = max(xs.min() - pad, 0), xs.max() + pad

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, axis in zip(axes, AXES):
        ax.imshow(a["image_rot"][y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        ax.contour(np.arange(a["mask_rot"].shape[1]), np.arange(a["mask_rot"].shape[0]),
                   a["mask_rot"], levels=[0.5], colors="c", linewidths=1)
        pair_dE = dbg[f"{axis}_pair_dE"]
        for (i, j), (r0, r1, c0, c1) in dbg["rects"].items():
            mirror = (-i, j) if axis == "major" else (i, -j)
            key = (i, j) if (i, j) in pair_dE else mirror if mirror in pair_dE else None
            if key is None:
                colour = "0.6"
            else:
                colour = "lime" if pair_dE[key] <= PARAMS["colour_jnd"] else "red"
            ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                                   fill=False, ec=colour, lw=1))
        if axis == "major":
            ax.axhline(a["cy"], color="w", ls="--", lw=1.2)
        else:
            ax.axvline(a["cx"], color="w", ls="--", lw=1.2)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_title(
            f"{axis} axis: colour {res[f'{axis}_colour_sym_pairs']} sym / "
            f"{res[f'{axis}_colour_asym_pairs']} asym | "
            f"bright {res[f'{axis}_bright_diff']*100:.1f}% | shape {res[f'{axis}_shape_diff']*100:.1f}%"
            f"\n-> {'SYMMETRIC' if res[f'{axis}_sym'] else 'asymmetric'}", fontsize=9)
    fig.suptitle(f"{isic_id} ({d['label']})   A = {res['A']}")
    fig.tight_layout()
    out = out_dir / f"step3_asym_{isic_id}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--method", default=DEFAULT_METHOD)
    ap.add_argument("--n", type=int, default=10, help="images per label")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figures", type=int, default=3, help="block overlays to save")
    args = ap.parse_args()

    out_dir = OUTPUT_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = args.ids or sample_ids(args.method, args.n, args.seed)

    rows = []
    for k, i in enumerate(ids):
        d = load_lesion(i, args.method)
        res = asymmetry(d["image"], d["mask"], return_debug=k < args.figures)
        if k < args.figures:
            draw_blocks(i, d, res, out_dir)
            res.pop("_debug")
        rows.append({"id": i, "label": d["label"], **res})
    df = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    cols = ["id", "label", "A", "area_px", "n_blocks"]
    for ax in AXES:
        cols += [f"{ax}_shape_diff", f"{ax}_bright_diff",
                 f"{ax}_colour_sym_pairs", f"{ax}_colour_asym_pairs"]
    show = df[cols].copy()
    for c in show.columns:
        if c.endswith("_diff"):
            show[c] = (show[c] * 100).round(1)
    show.columns = [c.replace("_colour_", "_c_").replace("_pairs", "").replace("_diff", "%")
                    for c in show.columns]
    print(show.to_string(index=False))

    print("\nA distribution by label:")
    print(pd.crosstab(df["label"], df["A"]).to_string())

    print("\nPass rate of each check (fraction of images symmetric on that axis):")
    checks = [f"{ax}_{c}_sym" for ax in AXES for c in ("shape", "bright", "colour")] + \
             [f"{ax}_sym" for ax in AXES]
    print(df.groupby("label")[checks].mean().round(2).T.to_string())

    print("\nMedian raw measures:")
    raw = [f"{ax}_{c}" for ax in AXES for c in
           ("shape_diff", "bright_diff", "mirror_nonoverlap", "colour_mean_dE")]
    print(df.groupby("label")[raw].median().round(3).T.to_string())

    if args.figures:
        print(f"\nBlock overlays: {out_dir}  (step3_asym_<id>.png)")


if __name__ == "__main__":
    main()
