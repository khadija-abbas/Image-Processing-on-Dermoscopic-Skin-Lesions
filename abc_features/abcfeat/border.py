"""B: border irregularity score (Kasmi & Mokrani 2016, Section 4.2).

The lesion contour is split into eight 45-degree slices (octants) around the
centroid, starting from the major principal axis. Each sub-contour is fitted
with a third-order polynomial (eq. 11); if the fitting error (eq. 12) exceeds
0.05 x length(sub-contour) the slice is irregular and scores 1. B = 0..8.

Interpretation choices (the paper does not spell these out):
  * The sub-contour is described as radius (distance from the centroid) as a
    function of polar angle, so y = r(theta) and p is a cubic in theta.
    Points are taken in contour order; where the contour folds back (a
    non-star-shaped slice) the fit is poor and the slice comes out irregular.
  * Eq. (12) is read as the RMS error sqrt(sum (p - y)^2 / N), with
    length(y) = N, the number of contour pixels in the slice.
    The literal formula sqrt((sum |p - y|)^2 / N) is also returned as a raw
    measure ("err_literal") but not used for the score.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.polynomial import Polynomial

from .utils import PARAMS, central_moments, principal_angle

TWO_PI = 2.0 * np.pi


def ordered_contour(mask: np.ndarray, cx: float, cy: float, phi: float):
    """Outer contour as (x, y, theta, r), starting near theta = 0, theta increasing.

    theta is the polar angle around the centroid measured from the major axis.
    """
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    x, y = c[:, 0], c[:, 1]
    theta = np.mod(np.arctan2(y - cy, x - cx) - phi, TWO_PI)
    r = np.hypot(x - cx, y - cy)

    # Make theta increase along the contour (overall unwrapped change is +2pi).
    if np.unwrap(theta)[-1] < np.unwrap(theta)[0]:
        x, y, theta, r = x[::-1], y[::-1], theta[::-1], r[::-1]
    start = int(np.argmin(theta))
    roll = lambda a: np.roll(a, -start)
    return roll(x), roll(y), roll(theta), roll(r)


def border(image: np.ndarray, mask: np.ndarray, params: dict = PARAMS, return_debug: bool = False) -> dict:
    """Compute the B score and raw measures. ``image`` is unused (kept for a common API)."""
    m = central_moments(mask)
    cx, cy = m["cx"], m["cy"]
    phi = principal_angle(mask)
    x, y, theta, r = ordered_contour(mask, cx, cy, phi)

    n_oct = params["n_octants"]
    width = TWO_PI / n_oct
    octant = np.minimum((theta / width).astype(int), n_oct - 1)

    out = {"B": 0, "contour_len": int(len(r)),
           # Extra raw shape measure (not in the paper's B): P^2 / (4 pi A), 1 = circle.
           "compactness": float(cv2.arcLength(np.c_[x, y].astype(np.float32), True) ** 2
                                / (4 * np.pi * m["area"])),
           # Fraction of contour pixels on the image edge: lesion cut off by the
           # frame, so the "border" there is the image edge, not the lesion's.
           "edge_frac": float(np.mean((x <= 0) | (y <= 0) | (x >= mask.shape[1] - 1)
                                      | (y >= mask.shape[0] - 1)))}
    debug = {"x": x, "y": y, "theta": theta, "r": r, "octant": octant,
             "cx": cx, "cy": cy, "phi": phi, "fits": {}}
    norm_errs = []
    for k in range(n_oct):
        sel = octant == k
        n = int(sel.sum())
        t, rr = theta[sel], r[sel]
        if n < params["spline_order"] + 2:
            # Too few points to fit a cubic (tiny lesion): treat as regular.
            err = err_lit = 0.0
        else:
            p = Polynomial.fit(t, rr, params["spline_order"])
            res = rr - p(t)
            err = float(np.sqrt(np.mean(res ** 2)))
            err_lit = float(np.abs(res).sum() / np.sqrt(n))
            debug["fits"][k] = p
        thr = params["border_err_frac"] * n
        irregular = n > 0 and err > thr
        out["B"] += int(irregular)
        # Error relative to the slice's own threshold (> 1 means irregular).
        rel = err / thr if thr > 0 else 0.0
        norm_errs.append(rel)
        out.update({
            f"oct{k}_n": n,
            f"oct{k}_err": err,
            f"oct{k}_err_literal": err_lit,
            f"oct{k}_err_rel": rel,
            # Scale-free alternative: RMS error / mean radius of the slice.
            f"oct{k}_err_over_r": err / float(rr.mean()) if n else 0.0,
            f"oct{k}_irregular": irregular,
        })

    out["B_literal"] = int(sum(out[f"oct{k}_err_literal"] > params["border_err_frac"] * out[f"oct{k}_n"]
                               for k in range(n_oct) if out[f"oct{k}_n"] > 0))
    out["err_rel_mean"] = float(np.mean(norm_errs))
    out["err_rel_max"] = float(np.max(norm_errs))
    out["err_over_r_mean"] = float(np.mean([out[f"oct{k}_err_over_r"] for k in range(n_oct)]))
    if return_debug:
        out["_debug"] = debug
    return out
