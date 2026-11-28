"""Step 2 check: draw the principal axes before and after alignment.

Left panel : median-filtered image, lesion contour, major (red) and minor
             (yellow) principal axes through the centroid at angle phi0.
Right panel: image rotated by -phi0; the axes are now horizontal / vertical.

    python check_axes.py                      # 4 automatically picked images
    python check_axes.py --ids ISIC_0000000 ISIC_0000002
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from abcfeat.utils import (DEFAULT_METHOD, OUTPUT_DIR, align_to_axes, central_moments,
                           list_ids, load_labels, load_lesion)


def elongation(mask: np.ndarray) -> float:
    """sqrt(major / minor eigenvalue) of the second-moment matrix (1 = round)."""
    m = central_moments(mask)
    cov = np.array([[m["m20"], m["m11"]], [m["m11"], m["m02"]]])
    lo, hi = np.linalg.eigvalsh(cov)
    return float(np.sqrt(hi / max(lo, 1e-9)))


def pick_ids(method: str, n_scan: int = 150, seed: int = 0) -> list[str]:
    """Two most elongated, the roundest, and one random malignant lesion."""
    rng = np.random.default_rng(seed)
    ids = list_ids(method)
    scan = rng.choice(ids, size=min(n_scan, len(ids)), replace=False)
    scores = {i: elongation(load_lesion(i, method)["mask"]) for i in scan}
    ranked = sorted(scores, key=scores.get)
    labels = load_labels()
    malignant = [i for i in ids if labels.get(i) == "malignant"
                 and i not in (ranked[-1], ranked[-2], ranked[0])]
    return [ranked[-1], ranked[-2], ranked[0], str(rng.choice(malignant))]


def contour_xy(mask: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea)[:, 0, :]


def axis_segment(cx, cy, angle, half_len):
    dx, dy = np.cos(angle) * half_len, np.sin(angle) * half_len
    return [cx - dx, cx + dx], [cy - dy, cy + dy]


def draw(isic_id: str, method: str, out_dir) -> dict:
    d = load_lesion(isic_id, method)
    a = align_to_axes(d["image"], d["mask"])
    cx, cy = a["centroid_orig"]
    phi = a["phi_rad"]
    half = 0.6 * max(d["mask"].shape)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    ax1.imshow(d["image"])
    c = contour_xy(d["mask"])
    ax1.plot(c[:, 0], c[:, 1], "c-", lw=1)
    ax1.plot(*axis_segment(cx, cy, phi, half), "r--", lw=1.5, label="major")
    ax1.plot(*axis_segment(cx, cy, phi + np.pi / 2, half), "y--", lw=1.5, label="minor")
    ax1.plot(cx, cy, "w+", ms=12, mew=2)
    ax1.set_xlim(0, d["mask"].shape[1]); ax1.set_ylim(d["mask"].shape[0], 0)
    ax1.set_title(f"original  phi0 = {a['phi_deg']:.1f} deg")
    ax1.legend(loc="lower right", fontsize=8)

    # Crop the rotated canvas to the lesion with a margin.
    ys, xs = np.nonzero(a["mask_rot"])
    pad = 25
    y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
    x0, x1 = max(xs.min() - pad, 0), xs.max() + pad
    ax2.imshow(a["image_rot"][y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    c2 = contour_xy(a["mask_rot"])
    ax2.plot(c2[:, 0], c2[:, 1], "c-", lw=1)
    ax2.axhline(a["cy"], color="r", ls="--", lw=1.5)
    ax2.axvline(a["cx"], color="y", ls="--", lw=1.5)
    ax2.plot(a["cx"], a["cy"], "w+", ms=12, mew=2)
    ax2.set_title("rotated by -phi0 (axes aligned)")

    fig.suptitle(f"{isic_id}  ({d['label']}, mask: {method}, elongation {elongation(d['mask']):.2f})")
    fig.tight_layout()
    out = out_dir / f"step2_axes_{isic_id}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)

    m_rot = central_moments(a["mask_rot"])
    return {"id": isic_id, "label": d["label"], "phi_deg": a["phi_deg"],
            "m11_ratio_after": m_rot["m11"] / max(m_rot["m20"], m_rot["m02"]),
            "major_horizontal": m_rot["m20"] >= m_rot["m02"],
            "area_before": int(d["mask"].sum()), "area_after": m_rot["area"], "file": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--method", default=DEFAULT_METHOD)
    args = ap.parse_args()

    out_dir = OUTPUT_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = args.ids or pick_ids(args.method)
    for i in ids:
        r = draw(i, args.method, out_dir)
        print(f"{r['id']} ({r['label']}): phi0 = {r['phi_deg']:6.1f} deg | after rotation "
              f"m11/max(m20,m02) = {r['m11_ratio_after']:+.4f}, major horizontal = {r['major_horizontal']} | "
              f"area {r['area_before']} -> {r['area_after']} | {r['file'].name}")


if __name__ == "__main__":
    main()
