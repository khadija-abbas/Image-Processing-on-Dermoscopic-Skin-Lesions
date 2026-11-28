"""C: colour score (Kasmi & Mokrani 2016, Section 4.3).

Six suspicious colours (white, black, red, light brown, dark brown, blue-grey)
are given as RGB values (Fig. 9). For each lesion pixel the Euclidean RGB
distance to each colour is computed; a pixel belongs to a colour if the
distance is below a threshold T. A colour is present if more than 5 % of the
lesion pixels belong to it. C = number of colours present (0..6).

Interpretation choices:
  * The paper's "normalised" distance gives white-black = 0.7783 and T = 0.4,
    but the normalisation is not stated (plain /255 or /(255*sqrt 3) do not
    give 0.7783). T is therefore kept at the same ratio to the white-black
    distance: T = 0.4 / 0.7783 * d(white, black), in RGB units (~149).
  * Each pixel is assigned to its nearest reference colour (if within T), so
    a pixel counts for at most one colour. The raw "within T" share for every
    colour (a pixel may count for several) is also returned.

``colour_assign`` is the general routine (any T, RGB or L*a*b* distance,
optional rejection of skin-coloured pixels); ``colour`` returns the paper's C
plus the tighter variant configured in PARAMS["colour_tight"].
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.color import rgb2lab

from .utils import PARAMS


def colour_threshold(params: dict = PARAMS) -> float:
    """The paper's T in RGB units (0..255 scale)."""
    ref = params["colours"]
    d_wb = np.linalg.norm(np.subtract(ref["white"], ref["black"], dtype=float))
    return params["colour_T"] / params["colour_T_ref"] * d_wb


def _to_space(rgb: np.ndarray, space: str) -> np.ndarray:
    """(N, 3) RGB 0..255 -> (N, 3) in the given space (float)."""
    rgb = np.asarray(rgb, dtype=float)
    if space == "rgb":
        return rgb
    return rgb2lab((rgb / 255.0)[None, :, :])[0]


def skin_colour(image: np.ndarray, mask: np.ndarray, inner: int = 5, outer: int = 20) -> np.ndarray | None:
    """Median RGB of a ring of skin around the lesion (None if the ring is empty)."""
    m = mask.astype(np.uint8)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = cv2.dilate(m, k(outer)).astype(bool) & ~cv2.dilate(m, k(inner)).astype(bool)
    # Drop pure-black pixels (dermoscope vignette).
    ring &= image.sum(axis=2) > 30
    if ring.sum() < 50:
        return None
    return np.median(image[ring].astype(float), axis=0)


def colour_assign(image, mask, params=PARAMS, T=None, space="rgb", skin_T=None):
    """Assign lesion pixels to their nearest reference colour.

    T      : threshold in the units of ``space`` (default: the paper's RGB T).
    space  : 'rgb' or 'lab' (Delta E in L*a*b*).
    skin_T : if set, lesion pixels within skin_T of the surrounding skin colour
             (same space) are left unassigned.
    Returns (label per lesion pixel, -1 = none), names, distances (N, 6).
    """
    names = list(params["colours"])
    ref = _to_space([params["colours"][n] for n in names], space)
    px = _to_space(image[mask], space)
    T = colour_threshold(params) if T is None else T

    dist = np.linalg.norm(px[:, None, :] - ref[None, :, :], axis=2)
    nearest = dist.argmin(axis=1)
    ok = dist[np.arange(len(px)), nearest] < T
    if skin_T is not None:
        skin = skin_colour(image, mask)
        if skin is not None:
            s = _to_space(skin[None, :], space)[0]
            ok &= np.linalg.norm(px - s, axis=1) >= skin_T
    return np.where(ok, nearest, -1), names, dist


def colour(image: np.ndarray, mask: np.ndarray, params: dict = PARAMS, return_debug: bool = False) -> dict:
    """Paper C (+ per-colour shares) and the tighter variant C_tight."""
    lab_px, names, dist = colour_assign(image, mask, params)
    T = colour_threshold(params)
    min_frac = params["colour_min_frac"]

    out = {"C": 0, "T_rgb": float(T), "unassigned_frac": float(np.mean(lab_px < 0))}
    present = []
    for k, name in enumerate(names):
        frac = float(np.mean(lab_px == k))
        out[f"{name}_frac"] = frac
        out[f"{name}_within_T_frac"] = float(np.mean(dist[:, k] < T))
        out[f"{name}_present"] = frac > min_frac
        out[f"{name}_mean_dist"] = float(dist[:, k].mean())
        if frac > min_frac:
            present.append(name)
    out["C"] = len(present)
    out["colours_present"] = "+".join(present)
    # C if pixels could count for several colours (the paper's literal wording).
    out["C_within_T"] = int(sum(out[f"{nm}_within_T_frac"] > min_frac for nm in names))
    out["lesion_mean_rgb"] = "/".join(str(int(round(v))) for v in image[mask].mean(axis=0))

    tight = params.get("colour_tight")
    if tight:
        lab_t, _, _ = colour_assign(image, mask, params, T=tight["T"], space=tight["space"],
                                    skin_T=tight.get("skin_T"))
        out["tight_unassigned_frac"] = float(np.mean(lab_t < 0))
        present_t = []
        for k, name in enumerate(names):
            frac = float(np.mean(lab_t == k))
            out[f"tight_{name}_frac"] = frac
            out[f"tight_{name}_present"] = frac > min_frac
            if frac > min_frac:
                present_t.append(name)
        out["C_tight"] = len(present_t)
        out["colours_present_tight"] = "+".join(present_t)

    if return_debug:
        label_map = np.full(mask.shape, -1, dtype=int)
        label_map[mask] = lab_px
        ref = np.array([params["colours"][n] for n in names], dtype=float)
        out["_debug"] = {"label_map": label_map, "names": names, "ref": ref}
        if tight:
            lm_t = np.full(mask.shape, -1, dtype=int)
            lm_t[mask] = lab_t
            out["_debug"]["label_map_tight"] = lm_t
    return out
