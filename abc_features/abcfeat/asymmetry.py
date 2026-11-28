"""A: asymmetry score (Kasmi & Mokrani 2016, Section 4.1).

The lesion is rotated so its principal axes are horizontal / vertical and
cross at the centroid (``utils.align_to_axes``). Two axes are tested:

  major : the horizontal line (major principal axis); compares the halves
          above and below it.
  minor : the vertical line (minor principal axis); compares left and right.

For each axis three checks are made (all must pass for the axis to be symmetric):

  colour     (4.1.1)  20 x 20 blocks with >= 75 % of their area in the lesion;
                      mean L*a*b* colour per block; a mirrored block pair is
                      colour-symmetric if Delta E <= 6; the axis passes if
                      symmetric pairs outnumber asymmetric pairs.
  brightness (4.1.2)  |mean L half 1 - mean L half 2| < 3 % of the mean lesion L.
  shape      (4.1.3)  |area half 1 - area half 2| < 2 % of the lesion area.

Score A = 0 if symmetric along both axes, 1 if along one, 2 otherwise.
"""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2lab

from .utils import PARAMS, align_to_axes

AXES = ("major", "minor")


def _halves(mask_rot: np.ndarray, cx: int, cy: int, axis: str):
    """Boolean masks of the two halves; the pixel row / column on the axis is excluded."""
    h, w = mask_rot.shape
    if axis == "major":                       # horizontal line y = cy
        rows = np.arange(h)[:, None]
        return mask_rot & (rows < cy), mask_rot & (rows > cy)
    cols = np.arange(w)[None, :]              # vertical line x = cx
    return mask_rot & (cols < cx), mask_rot & (cols > cx)


def _block_grid(mask_rot, lab, cx, cy, bs, min_inside):
    """Blocks on a grid mirrored about both axes.

    Block (i, j) with i, j in {..., -2, -1, 1, 2, ...}: i > 0 covers rows
    cy+1+bs*(i-1) .. cy+bs*i, i < 0 covers the mirror rows above cy (same for
    columns j around cx). So the mirror of (i, j) across the major axis is
    (-i, j) and across the minor axis is (i, -j), and the pixels map exactly.

    Returns ({(i, j): mean Lab of lesion pixels}, {(i, j): (r0, r1, c0, c1)})
    for blocks with >= min_inside of their area inside the lesion.
    """
    h, w = mask_rot.shape

    def spans(c, size):
        out = {}
        k = 1
        while c + 1 + bs * (k - 1) < size or c - bs * k >= 0:
            lo, hi = c + 1 + bs * (k - 1), c + 1 + bs * k        # positive side
            if hi <= size:
                out[k] = (lo, hi)
            lo, hi = c - bs * k, c - bs * (k - 1)                 # negative side
            if lo >= 0:
                out[-k] = (lo, hi)
            k += 1
        return out

    rspans, cspans = spans(cy, h), spans(cx, w)
    # Only look at rows / columns that touch the lesion.
    ys, xs = np.nonzero(mask_rot)
    rspans = {k: s for k, s in rspans.items() if s[1] > ys.min() and s[0] <= ys.max()}
    cspans = {k: s for k, s in cspans.items() if s[1] > xs.min() and s[0] <= xs.max()}

    blocks, rects = {}, {}
    need = min_inside * bs * bs
    for i, (r0, r1) in rspans.items():
        for j, (c0, c1) in cspans.items():
            m = mask_rot[r0:r1, c0:c1]
            n = int(m.sum())
            if n >= need:
                blocks[(i, j)] = lab[r0:r1, c0:c1][m].mean(axis=0)
                rects[(i, j)] = (r0, r1, c0, c1)
    return blocks, rects


def _colour_check(blocks: dict, axis: str, jnd: float) -> dict:
    n_sym = n_asym = n_unpaired = 0
    dists = []
    pair_dE = {}                      # (i, j) of the counted block -> Delta E
    for (i, j), col in blocks.items():
        mirror = (-i, j) if axis == "major" else (i, -j)
        # Count each pair once: the half with i > 0 (major) or j > 0 (minor).
        if (axis == "major" and i < 0) or (axis == "minor" and j < 0):
            if mirror not in blocks:
                n_unpaired += 1
            continue
        if mirror not in blocks:
            n_unpaired += 1
            continue
        d = float(np.linalg.norm(col - blocks[mirror]))
        dists.append(d)
        pair_dE[(i, j)] = d
        if d <= jnd:
            n_sym += 1
        else:
            n_asym += 1
    return {
        "n_pairs": n_sym + n_asym, "n_sym": n_sym, "n_asym": n_asym,
        "n_unpaired": n_unpaired,
        "mean_dE": float(np.mean(dists)) if dists else np.nan,
        # No pairs (lesion smaller than ~2 blocks): no colour evidence -> treat as symmetric.
        "sym": n_sym > n_asym if dists else True,
        "pair_dE": pair_dE,
    }


def asymmetry(image: np.ndarray, mask: np.ndarray, params: dict = PARAMS,
              aligned: dict | None = None, return_debug: bool = False) -> dict:
    """Compute the A score and its raw measures for one lesion.

    image: RGB uint8, mask: bool (both as returned by ``utils.load_lesion``).
    Pass ``aligned`` (output of ``align_to_axes``) to reuse an existing rotation.
    """
    a = aligned or align_to_axes(image, mask)
    m, cx, cy = a["mask_rot"], int(a["cx"]), int(a["cy"])
    lab = rgb2lab(a["image_rot"])
    L = lab[..., 0]

    area = int(m.sum())
    mean_L = float(L[m].mean())
    blocks, rects = _block_grid(m, lab, cx, cy, params["block_size"], params["block_min_inside"])

    out = {"A": None, "phi_deg": a["phi_deg"], "area_px": area, "mean_L": mean_L,
           "n_blocks": len(blocks)}
    n_sym_axes = 0
    debug = {"aligned": a, "rects": rects}
    for axis in AXES:
        h1, h2 = _halves(m, cx, cy, axis)
        a1, a2 = int(h1.sum()), int(h2.sum())

        shape_diff = abs(a1 - a2) / area
        bright_diff = abs(float(L[h1].mean()) - float(L[h2].mean())) / mean_L if a1 and a2 else 1.0
        # Extra raw measure (not used in the score): non-overlapping area when one
        # half is mirrored onto the other, as a fraction of the lesion area.
        mirrored = m[::-1, :] if axis == "major" else m[:, ::-1]
        nonoverlap = float((m ^ mirrored).sum()) / (2 * area)

        col = _colour_check(blocks, axis, params["colour_jnd"])
        shape_sym = shape_diff < params["shape_frac"]
        bright_sym = bright_diff < params["brightness_frac"]
        sym = shape_sym and bright_sym and col["sym"]
        n_sym_axes += sym
        debug[f"{axis}_pair_dE"] = col["pair_dE"]

        out.update({
            f"{axis}_shape_diff": shape_diff,
            f"{axis}_bright_diff": bright_diff,
            f"{axis}_mirror_nonoverlap": nonoverlap,
            f"{axis}_colour_pairs": col["n_pairs"],
            f"{axis}_colour_sym_pairs": col["n_sym"],
            f"{axis}_colour_asym_pairs": col["n_asym"],
            f"{axis}_colour_unpaired": col["n_unpaired"],
            f"{axis}_colour_mean_dE": col["mean_dE"],
            f"{axis}_shape_sym": shape_sym,
            f"{axis}_bright_sym": bright_sym,
            f"{axis}_colour_sym": col["sym"],
            f"{axis}_sym": sym,
        })

    out["A"] = 2 - n_sym_axes
    if return_debug:
        out["_debug"] = debug
    return out
