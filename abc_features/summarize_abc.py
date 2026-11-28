"""One-page visual summary of output/abc_features_<method>.csv.

Panels:
  top     how A, B, C, C_tight (and D, if extracted) are spread in benign vs
          malignant lesions (% of each group, so 1,639 benign and 193
          malignant are comparable)
  bottom  the total score (TDS = 1.3A + 0.1B + 0.5C + 0.5D, or TDS_ABC
          without D) with cut-offs, and the AUC of each score and of the
          most useful raw measures

    python summarize_abc.py                 # ensemble
    python summarize_abc.py --method selected
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from abcfeat.utils import DEFAULT_METHOD, OUTPUT_DIR

BENIGN, MALIGNANT = "#2a78d6", "#eb6834"      # validated categorical slots 1, 2
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

AUC_FEATURES = [
    ("TDS", "TDS (A, B, C, D) paper formula", "score"),
    ("D", "D  structures", "score"),
    ("D_veil_F10", "lesion red minus skin red (veil F10)", "raw"),
    ("D_fd", "fractal dimension of border", "raw"),
    ("D_AI", "asymmetry index (mirror XOR)", "raw"),
    ("TDS_ABC_tight", "TDS (A, B, C_tight)", "score"),
    ("TDS_ABC", "TDS (A, B, C)", "score"),
    ("A", "A  asymmetry", "score"),
    ("C_tight", "C_tight  colour", "score"),
    ("C", "C  colour (paper)", "score"),
    ("B", "B  border", "score"),
    ("A_major_colour_mean_dE", "colour difference between halves", "raw"),
    ("A_major_bright_diff", "brightness difference between halves", "raw"),
    ("C_tight_red_frac", "share of red pixels", "raw"),
    ("B_compactness", "compactness (perimeter^2 / area)", "raw"),
    ("A_major_shape_diff", "area difference between halves", "raw"),
]


def auc(y, s):
    s = np.asarray(s, float)
    p, n = s[y], s[~y]
    return ((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))


def auc_dir(y, s):
    """(AUC as a separation strength >= 0.5, True if the measure is LOWER in melanoma)."""
    a = auc(y, s)
    return (a, False) if a >= 0.5 else (1 - a, True)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, df, col, title, subtitle):
    values = np.arange(int(df[col].min()), int(df[col].max()) + 1)
    w = 0.38
    for k, (lab, colour) in enumerate((("benign", BENIGN), ("malignant", MALIGNANT))):
        s = df.loc[df["label"] == lab, col]
        pct = [100 * np.mean(s == v) for v in values]
        x = values + (k - 0.5) * (w + 0.02)
        ax.bar(x, pct, w, color=colour, label=lab, edgecolor=SURFACE, linewidth=1)
    ax.set_xticks(values)
    ax.set_ylabel("% of group", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=20)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")
    style(ax)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default=DEFAULT_METHOD)
    args = ap.parse_args()

    df = pd.read_csv(OUTPUT_DIR / f"abc_features_{args.method}.csv")
    df = df[df["label"].isin(["benign", "malignant"])]
    y = (df["label"] == "malignant").to_numpy()
    nb, nm = int((~y).sum()), int(y.sum())

    has_d = "D" in df.columns and df["D"].notna().all()
    top_panels = [("A", "A  asymmetry (0-2)",
                   f"AUC {auc(y, df['A']):.2f} | {np.mean(df.loc[y, 'A'] == 2):.0%} of malignant score 2"),
                  ("B", "B  border (0-8)",
                   f"AUC {auc(y, df['B']):.2f} | {np.mean(df['B'] == 0):.0%} of all lesions score 0"),
                  ("C", "C  colour, paper (0-6)", f"AUC {auc(y, df['C']):.2f}"),
                  ("C_tight", "C_tight  colour, stricter (0-6)", f"AUC {auc(y, df['C_tight']):.2f}")]
    if has_d:
        top_panels.append(("D", "D  structures (0-5)",
                           f"AUC {auc(y, df['D']):.2f} | {np.mean(df['D'] == 2):.0%} of all lesions score 2"))

    fig = plt.figure(figsize=(4.3 * len(top_panels), 11), facecolor=SURFACE)
    gs = fig.add_gridspec(2, len(top_panels), height_ratios=[1, 1.15], hspace=0.5, wspace=0.3)
    bottom = gs[1, :].subgridspec(1, 2, width_ratios=[1.05, 1], wspace=0.55)
    for k, (col, title, sub) in enumerate(top_panels):
        ax = fig.add_subplot(gs[0, k])
        grouped_bars(ax, df, col, title, sub)
    ax.legend(frameon=False, fontsize=9, loc="best")

    # --- combined score ---------------------------------------------------
    ax5 = fig.add_subplot(bottom[0])
    tcol = "TDS" if has_d else "TDS_ABC"
    t = df[tcol].to_numpy()
    bins = np.arange(0, np.ceil(t.max() * 2) / 2 + 0.01, 0.5)
    centers = bins[:-1] + 0.25
    for k, (mask, colour, lab) in enumerate(((~y, BENIGN, f"benign (n={nb})"),
                                             (y, MALIGNANT, f"malignant (n={nm})"))):
        h, _ = np.histogram(t[mask], bins=bins)
        ax5.bar(centers + (k - 0.5) * 0.2, 100 * h / mask.sum(), 0.19, color=colour,
                label=lab, edgecolor=SURFACE, linewidth=1)
    # best balanced cut-off on this data vs the paper's
    cands = np.unique(t)
    j = np.argmax([(t[y] >= c).mean() + (t[~y] < c).mean() for c in cands])
    best = cands[j]
    notes = []
    top = ax5.get_ylim()[1]
    cuts = [(best, "best cut-off here", "-")]
    cuts += ([(4.75, "paper: benign below", "--"), (5.45, "paper: melanoma above", ":")] if has_d
             else [(4.75, "paper's cut-off (meant for A+B+C+D)", "--")])
    for thr, name, ls in cuts:
        sens, spec = (t[y] >= thr).mean(), (t[~y] < thr).mean()
        ax5.axvline(thr, color=INK, ls=ls, lw=1.2)
        ax5.text(thr, top * 1.01, f"{thr:.2f}", color=INK, fontsize=8.5, ha="center", va="bottom")
        notes.append(f"{dict([('-', 'solid'), ('--', 'dashed'), (':', 'dotted')])[ls]} line = {name} {thr:.2f}: "
                     f"catches {sens:.0%} of melanomas, clears {spec:.0%} of benign")
    ax5.set_ylim(0, top)
    ax5.set_xlabel(("TDS = 1.3 A + 0.1 B + 0.5 C + 0.5 D" if has_d else "TDS_ABC = 1.3 A + 0.1 B + 0.5 C")
                   + "   (higher = more suspicious)", color=INK2, fontsize=9)
    ax5.set_ylabel("% of group", color=INK2, fontsize=9)
    ax5.set_title("Total dermoscopy score" if has_d else "Combined score", loc="left",
                  color=INK, fontsize=11, weight="bold", pad=64 if has_d else 52)
    extra = (f"without D: {auc(y, df['TDS_ABC']):.2f}" if has_d
             else f"C_tight version: {auc(y, df['TDS_ABC_tight']):.2f}")
    ax5.text(0, 1.05, f"AUC {auc(y, t):.2f}  ({extra})\n"
             + "\n".join(notes), transform=ax5.transAxes, color=INK2, fontsize=8.5, va="bottom")
    ax5.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax5)

    # --- AUC ranking ------------------------------------------------------
    ax6 = fig.add_subplot(bottom[1])
    feats = [(c, n, kind) for c, n, kind in AUC_FEATURES if c in df.columns]
    res = [auc_dir(y, df[c]) for c, _, _ in feats]
    vals = [a for a, _ in res]
    feats = [(c, n + ("  (lower in melanoma)" if flip else ""), kind)
             for (c, n, kind), (_, flip) in zip(feats, res)]
    order = np.argsort(vals)
    ypos = np.arange(len(order))
    colours = ["#2a78d6" if feats[i][2] == "score" else "#86b6ef" for i in order]
    ax6.barh(ypos, [vals[i] - 0.5 for i in order], left=0.5, color=colours,
             edgecolor=SURFACE, linewidth=1, height=0.7)
    for p, i in zip(ypos, order):
        ax6.text(vals[i] + 0.005, p, f"{vals[i]:.2f}", va="center", color=INK, fontsize=8.5)
    ax6.set_yticks(ypos, [feats[i][1] for i in order], fontsize=9, color=INK)
    ax6.axvline(0.5, color=INK2, lw=1)
    ax6.set_xlim(0.5, 1.0)
    ax6.set_xlabel("AUC  (0.5 = coin flip, 1.0 = perfect)", color=INK2, fontsize=9)
    ax6.set_title("Which measures separate melanoma from benign?", loc="left",
                  color=INK, fontsize=11, weight="bold", pad=20)
    ax6.text(0, 1.02, "dark = final scores, light = underlying raw measures; "
             "AUC shown as separation strength",
             transform=ax6.transAxes, color=INK2, fontsize=8.5, va="bottom")
    style(ax6)
    ax6.yaxis.grid(False)
    ax6.xaxis.grid(True, color=GRID, lw=0.8)

    fig.suptitle(f"{'ABCD' if has_d else 'ABC'} features (Kasmi & Mokrani 2016"
                 f"{'' if has_d else ', no D'}) on {len(df)} lesions "
                 f"({nb} benign, {nm} malignant), masks: {args.method}",
                 x=0.06, ha="left", color=INK, fontsize=14, weight="bold")
    out = OUTPUT_DIR / f"abc_summary_{args.method}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor=SURFACE)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
