"""Step 4 check: B (border) on a small stratified sample.

Prints per-image results and the B distribution by label, and saves slice
overlays: left = image with the 8 octants (contour red = irregular slice,
green = regular, white = fitted cubic); right = radius vs angle with the fits.

    python check_border.py                        # 10 benign + 10 malignant
    python check_border.py --n 25 --seed 1 --figures 4
    python check_border.py --ids ISIC_0000002
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from abcfeat.border import border
from abcfeat.utils import DEFAULT_METHOD, OUTPUT_DIR, PARAMS, load_lesion, sample_ids


def draw(isic_id, d, res, out_dir):
    g = res["_debug"]
    n_oct = PARAMS["n_octants"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    ax1.imshow(d["image"])
    half = 0.75 * max(np.ptp(g["x"]), np.ptp(g["y"]))
    for k in range(n_oct):
        a = g["phi"] + k * 2 * np.pi / n_oct
        ax1.plot([g["cx"], g["cx"] + half * np.cos(a)], [g["cy"], g["cy"] + half * np.sin(a)],
                 color="w", lw=0.8, ls=":")
        sel = g["octant"] == k
        bad = res[f"oct{k}_irregular"]
        ax1.plot(g["x"][sel], g["y"][sel], ".", ms=2, color="red" if bad else "lime")
        if k in g["fits"]:
            t = np.linspace(g["theta"][sel].min(), g["theta"][sel].max(), 60)
            rr = g["fits"][k](t)
            ax1.plot(g["cx"] + rr * np.cos(t + g["phi"]), g["cy"] + rr * np.sin(t + g["phi"]),
                     "w-", lw=1)
        am = g["phi"] + (k + 0.5) * 2 * np.pi / n_oct
        ax1.text(g["cx"] + 0.55 * half * np.cos(am), g["cy"] + 0.55 * half * np.sin(am), str(k),
                 color="yellow", ha="center", va="center", fontsize=10, weight="bold")
    pad = 30
    ax1.set_xlim(g["x"].min() - pad, g["x"].max() + pad)
    ax1.set_ylim(g["y"].max() + pad, g["y"].min() - pad)
    ax1.set_title(f"B = {res['B']}  (red = irregular slice, white = cubic fit)")

    for k in range(n_oct):
        sel = g["octant"] == k
        bad = res[f"oct{k}_irregular"]
        ax2.plot(np.degrees(g["theta"][sel]), g["r"][sel], ".", ms=2, color="red" if bad else "green")
        if k in g["fits"]:
            t = np.linspace(g["theta"][sel].min(), g["theta"][sel].max(), 60)
            ax2.plot(np.degrees(t), g["fits"][k](t), "k-", lw=1)
        ax2.text((k + 0.5) * 45, ax2.get_ylim()[1] if k else g["r"].max(),
                 f"{res[f'oct{k}_err']:.1f}/{PARAMS['border_err_frac'] * res[f'oct{k}_n']:.1f}",
                 ha="center", va="bottom", fontsize=7)
    for k in range(1, n_oct):
        ax2.axvline(k * 45, color="0.7", lw=0.6)
    ax2.set_xlabel("angle from major axis (deg)")
    ax2.set_ylabel("radius (px)")
    ax2.set_title("radius vs angle per slice; labels = RMS error / threshold", fontsize=9)

    fig.suptitle(f"{isic_id} ({d['label']})")
    fig.tight_layout()
    out = out_dir / f"step4_border_{isic_id}.png"
    fig.savefig(out, dpi=110)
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
        res = border(d["image"], d["mask"], return_debug=k < args.figures)
        if k < args.figures:
            draw(i, d, res, out_dir)
            res.pop("_debug")
        rows.append({"id": i, "label": d["label"], **res})
    df = pd.DataFrame(rows)

    pd.set_option("display.width", 220)
    n_oct = PARAMS["n_octants"]
    show = df[["id", "label", "B", "B_literal", "contour_len", "compactness",
               "err_rel_mean", "err_rel_max", "err_over_r_mean", "edge_frac"]].round(3)
    print(show.to_string(index=False))

    print("\nB distribution by label:")
    print(pd.crosstab(df["label"], df["B"]).to_string())
    print("\nB (literal eq. 12) distribution by label:")
    print(pd.crosstab(df["label"], df["B_literal"]).to_string())

    print("\nMedian raw measures by label:")
    print(df.groupby("label")[["B", "compactness", "err_rel_mean", "err_rel_max",
                               "err_over_r_mean"]].median().round(3).T.to_string())

    if args.figures:
        print(f"\nSlice overlays: {out_dir}  (step4_border_<id>.png)")


if __name__ == "__main__":
    main()
