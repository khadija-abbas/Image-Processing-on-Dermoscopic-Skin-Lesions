"""Step 5 check: C (colour) on a small stratified sample.

Prints per-image results, the C distribution and how often each colour is
present by label, and saves colour maps (lesion pixels painted with their
reference colour; magenta = no colour within T) with a share bar chart.

    python check_colour.py                        # 10 benign + 10 malignant
    python check_colour.py --n 25 --seed 1 --figures 4
    python check_colour.py --ids ISIC_0000002
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from abcfeat.colour import colour
from abcfeat.utils import DEFAULT_METHOD, OUTPUT_DIR, PARAMS, load_lesion, sample_ids

NAMES = list(PARAMS["colours"])


def draw(isic_id, d, res, out_dir):
    g = res["_debug"]
    lm = g["label_map"]
    ys, xs = np.nonzero(d["mask"])
    pad = 20
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, lm.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, lm.shape[1])

    def painted(label_map):
        paint = (d["image"] * 0.35).astype(np.uint8)                          # dim the skin
        for k in range(len(g["names"])):
            paint[label_map == k] = g["ref"][k].astype(np.uint8)
        paint[(label_map == -1) & d["mask"]] = (255, 0, 255)
        return paint[y0:y1, x0:x1]

    tight = PARAMS["colour_tight"]
    fig, (a1, a2, a3, a4) = plt.subplots(1, 4, figsize=(19, 5), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    a1.imshow(d["image"][y0:y1, x0:x1])
    a1.contour(d["mask"][y0:y1, x0:x1], levels=[0.5], colors="c", linewidths=1)
    a1.set_title("image")
    a2.imshow(painted(lm))
    a2.set_title(f"paper: RGB T = {res['T_rgb']:.0f}  ->  C = {res['C']}", fontsize=9)
    a3.imshow(painted(g["label_map_tight"]))
    a3.set_title(f"tight: {tight['space'].upper()} T = {tight['T']:g}  ->  C_tight = {res['C_tight']}"
                 "\n(magenta = no colour within T)", fontsize=9)
    for a in (a1, a2, a3):
        a.set_xticks([]); a.set_yticks([])

    yy = np.arange(len(NAMES))
    cols = [tuple(c / 255) for c in g["ref"]]
    a4.barh(yy - 0.2, [res[f"{n}_frac"] for n in NAMES], 0.4, color=cols, edgecolor="k", label="paper")
    a4.barh(yy + 0.2, [res[f"tight_{n}_frac"] for n in NAMES], 0.4, color=cols, edgecolor="k",
            hatch="//", label="tight")
    a4.axvline(PARAMS["colour_min_frac"], color="r", ls="--", lw=1, label="5 %")
    a4.set_yticks(yy, NAMES)
    a4.set_xlim(0, 1)
    a4.invert_yaxis()
    a4.set_xlabel("share of lesion pixels")
    a4.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"{isic_id} ({d['label']})   mean lesion RGB {res['lesion_mean_rgb']}")
    fig.tight_layout()
    fig.savefig(out_dir / f"step5_colour_{isic_id}.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--method", default=DEFAULT_METHOD)
    ap.add_argument("--n", type=int, default=10, help="images per label")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figures", type=int, default=3)
    args = ap.parse_args()

    out_dir = OUTPUT_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = args.ids or sample_ids(args.method, args.n, args.seed)

    rows = []
    for k, i in enumerate(ids):
        d = load_lesion(i, args.method)
        res = colour(d["image"], d["mask"], return_debug=k < args.figures)
        if k < args.figures:
            draw(i, d, res, out_dir)
            res.pop("_debug")
        rows.append({"id": i, "label": d["label"], **res})
    df = pd.DataFrame(rows)

    print(f"T = {df['T_rgb'].iloc[0]:.1f} RGB units\n")
    pd.set_option("display.width", 220)
    show = df[["id", "label", "C", "C_tight", "colours_present", "colours_present_tight",
               "unassigned_frac", "tight_unassigned_frac"]].copy()
    for c in show.columns:
        if c.endswith("_frac"):
            show[c] = (show[c] * 100).round(0).astype(int)
    show.columns = [c.replace("_frac", "%").replace("colours_present", "present") for c in show.columns]
    print(show.to_string(index=False))

    print("\nC distribution by label:")
    print(pd.crosstab(df["label"], df["C"]).to_string())
    print("\nC (pixel may count for several colours) by label:")
    print(pd.crosstab(df["label"], df["C_within_T"]).to_string())
    print("\nC_tight distribution by label:")
    print(pd.crosstab(df["label"], df["C_tight"]).to_string())
    print("\nHow often each colour is present, by label (paper | tight):")
    cols = [f"{n}_present" for n in NAMES] + [f"tight_{n}_present" for n in NAMES]
    print(df.groupby("label")[cols].mean().round(2).T.to_string())
    y = (df["label"] == "malignant").to_numpy()
    if y.any() and (~y).any():
        for col in ("C", "C_tight"):
            s = df[col].to_numpy(float)
            p, n = s[y], s[~y]
            auc = ((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))
            print(f"AUC {col}: {auc:.3f}")

    if args.figures:
        print(f"\nColour maps: {out_dir}  (step5_colour_<id>.png)")


if __name__ == "__main__":
    main()
