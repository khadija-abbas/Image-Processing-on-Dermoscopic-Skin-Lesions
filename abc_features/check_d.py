"""Check D (dermoscopic structures) on a small stratified sample.

Prints per-image parts of D, the D distribution, how often each part fires,
median raw measures and AUCs by label. Also sanity-checks the geometry
measures on synthetic shapes (ellipse: S1 ~ 1, fd ~ 1, AI ~ 0).

    python check_d.py                 # 10 benign + 10 malignant
    python check_d.py --n 50 --seed 1
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from abcfeat.structures import geometry, structures
from abcfeat.utils import DEFAULT_METHOD, load_lesion, sample_ids


def synthetic_checks():
    h, w = 400, 400
    img = np.full((h, w, 3), 128, np.uint8)
    ell = np.zeros((h, w), np.uint8)
    cv2.ellipse(ell, (200, 200), (150, 80), 30, 0, 360, 1, -1)
    star = np.zeros((h, w), np.uint8)
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = 120 + 40 * np.sin(9 * t) + 15 * np.sin(23 * t)
    pts = np.c_[200 + r * np.cos(t), 200 + r * np.sin(t)].astype(np.int32)
    cv2.fillPoly(star, [pts], 1)
    for name, m in (("ellipse", ell), ("spiky star", star)):
        g = geometry(img, m.astype(bool))
        print(f"  {name:10s}: fd {g['fd']:.3f}  AI {g['AI']:.3f}  S1 {g['S1']:.3f}  S2 {g['S2']:.2f}"
              f"  -> geom {g['geom']} ({g['geom_rule']})")


def auc(y, s):
    s = np.asarray(s, float)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    p, n = s[y], s[~y]
    return ((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--method", default=DEFAULT_METHOD)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Synthetic shapes:")
    synthetic_checks()

    ids = args.ids or sample_ids(args.method, args.n, args.seed)
    rows = []
    for i in ids:
        d = load_lesion(i, args.method)
        rows.append({"id": i, "label": d["label"],
                     **structures(d["image"], d["mask"], d["image_raw"])})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    cols = ["id", "label", "D", "network", "network_frac", "veil", "veil_F3", "veil_F10",
            "geom", "geom_rule", "fd", "AI", "S1", "S2"]
    print("\n" + df[cols].round(3).to_string(index=False))

    print("\nD distribution by label:")
    print(pd.crosstab(df["label"], df["D"]).to_string())
    print("\nHow often each part fires:")
    print(df.groupby("label")[["network", "veil"]].mean().round(2).T.to_string())
    print(pd.crosstab(df["label"], df["geom_rule"]).to_string())
    print("\nMedian raw measures:")
    raw = ["network_frac", "network_WL_median", "network_WE_median", "network_WE_p90",
           "veil_F3", "veil_F10", "fd", "AI", "S1", "S2"]
    print(df.groupby("label")[raw].median().round(3).T.to_string())
    y = (df["label"] == "malignant").to_numpy()
    if y.any() and (~y).any():
        print("\nAUC: " + ", ".join(f"{c} {auc(y, df[c]):.2f}" for c in ["D"] + raw))


if __name__ == "__main__":
    main()
