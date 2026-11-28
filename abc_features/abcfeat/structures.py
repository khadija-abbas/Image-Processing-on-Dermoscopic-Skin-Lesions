"""D: dermoscopic structures score (Kasmi & Mokrani 2016, Section 4.4).

    D = pigment network (0/1) + blue-white veil (0/1) + geometry score (0, 2 or 3)
      = 0..5

4.4.1 Pigment network (after Anantha et al. 2004)
    Greyscale image cut into 20 x 20 blocks (>= 75 % inside the lesion).
    Laws masks L = [1 2 1], E = [-1 2 -1] are convolved with the block;
    WL = (1/40) sum WL(i,j)^2 and WE likewise (eqs. 13-14). A block is
    network if WL > 90 000, WE > 90 000, mean R > 45 and (R + G)/2 > 55.
    Interpretation choices: the 1 x 3 masks are applied along rows as written;
    they run on the image BEFORE the 11 x 11 median filter (which would erase
    the thin network lines); and since the paper does not say how many blocks
    make a "network lesion", it is called present if >= 10 % of blocks are
    network (PARAMS["network_min_frac"]).

4.4.2 Blue-white veil (after Celebi et al. 2008)
    F3 = B_L / (R_L + G_L + B_L), F10 = R_L - R_s, with (R_L, G_L, B_L) the
    average lesion colour and R_s the average red of the surrounding skin.
    Fig. 10 tree. Read literally, its last branch ("F10 > -180 -> no veil,
    else veil") would make the F10 > -30 test redundant, so it is read as:
    veil if F3 > 0.2 and -180 < F10 <= -30.

4.4.3 Geometry (Fig. 12 classifier)
    fd  fractal dimension of the contour by box counting (eqs. 17-19)
    AI  asymmetry index, 1/2 sum_k dA_k / A_L over the two principal axes
        (eq. 20); dA_k = area of the non-overlapping region (XOR) when the
        lesion is mirrored about axis k
    S1  ellipticity from the affine moment invariant (eqs. 21-22); 1 = ellipse
    S2  circularity m_R / sigma_R of the centroid-to-contour distances (23-25)
    Score: S1 > 0.85 and AI > 0.4 -> 3; elif S2 < 0.85 and AI > 0.55 -> 2;
           elif fd > 1 -> 2; else 0.
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import PARAMS, align_to_axes, central_moments


# --------------------------------------------------------------------------
# 4.4.1 Pigment network
# --------------------------------------------------------------------------
def pigment_network(image_raw: np.ndarray, mask: np.ndarray, params: dict = PARAMS) -> dict:
    bs = params["block_size"]
    grey = cv2.cvtColor(image_raw, cv2.COLOR_RGB2GRAY).astype(np.float64)
    kL = np.array([params["laws_L"]], dtype=np.float64)         # 1 x 3, along rows
    kE = np.array([params["laws_E"]], dtype=np.float64)
    resp_L = cv2.filter2D(grey, -1, kL, borderType=cv2.BORDER_REFLECT)
    resp_E = cv2.filter2D(grey, -1, kE, borderType=cv2.BORDER_REFLECT)

    ys, xs = np.nonzero(mask)
    y0, x0 = ys.min(), xs.min()
    n_blocks = n_net = 0
    wl_all, we_all = [], []
    need = params["block_min_inside"] * bs * bs
    for r in range(y0, ys.max() + 1, bs):
        for c in range(x0, xs.max() + 1, bs):
            m = mask[r:r + bs, c:c + bs]
            if m.shape != (bs, bs) or m.sum() < need:
                continue
            n_blocks += 1
            WL = (resp_L[r:r + bs, c:c + bs] ** 2).sum() / 40.0
            WE = (resp_E[r:r + bs, c:c + bs] ** 2).sum() / 40.0
            R = image_raw[r:r + bs, c:c + bs, 0].mean()
            G = image_raw[r:r + bs, c:c + bs, 1].mean()
            wl_all.append(WL)
            we_all.append(WE)
            if (WL > params["network_TL1"] and WE > params["network_TL2"]
                    and R > params["network_TL3"] and (R + G) / 2 > params["network_TL4"]):
                n_net += 1

    frac = n_net / n_blocks if n_blocks else 0.0
    return {
        "network": int(n_blocks > 0 and frac >= params["network_min_frac"]),
        "network_blocks": n_blocks, "network_blocks_pos": n_net, "network_frac": frac,
        "network_WL_median": float(np.median(wl_all)) if wl_all else np.nan,
        "network_WE_median": float(np.median(we_all)) if we_all else np.nan,
        "network_WE_p90": float(np.percentile(we_all, 90)) if we_all else np.nan,
    }


# --------------------------------------------------------------------------
# 4.4.2 Blue-white veil
# --------------------------------------------------------------------------
def skin_ring(mask: np.ndarray, inner: int, outer: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m, k(outer)).astype(bool) & ~cv2.dilate(m, k(inner)).astype(bool)


def blue_white_veil(image: np.ndarray, mask: np.ndarray, params: dict = PARAMS) -> dict:
    R, G, B = (image[mask][:, k].astype(float).mean() for k in range(3))
    ring = skin_ring(mask, *params["skin_ring"]) & (image.sum(axis=2) > 30)   # drop black vignette
    Rs = float(image[ring][:, 0].mean()) if ring.sum() >= 50 else np.nan
    F3 = B / (R + G + B)
    F10 = R - Rs if not np.isnan(Rs) else np.nan
    veil = (F3 > params["veil_F3"] and not np.isnan(F10)
            and params["veil_F10_lo"] < F10 <= params["veil_F10_hi"])
    return {"veil": int(veil), "veil_F3": float(F3), "veil_F10": float(F10), "skin_R": Rs}


# --------------------------------------------------------------------------
# 4.4.3 Geometry
# --------------------------------------------------------------------------
def fractal_dimension(mask: np.ndarray, sizes) -> float:
    """Box-counting dimension of the lesion contour (slope of log N(r) vs log 1/r)."""
    # Pad so a lesion touching (or filling) the frame still has a closed contour.
    m = np.pad(mask.astype(np.uint8), 1)
    edge = (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)
    ys, xs = np.nonzero(edge)
    edge = edge[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sizes = [s for s in sizes if s < min(edge.shape)] or [sizes[0]]
    counts = []
    for s in sizes:
        h, w = -(-edge.shape[0] // s) * s, -(-edge.shape[1] // s) * s
        padded = np.zeros((h, w), bool)
        padded[:edge.shape[0], :edge.shape[1]] = edge
        counts.append(padded.reshape(h // s, s, w // s, s).any(axis=(1, 3)).sum())
    if len(sizes) < 2:
        return np.nan
    slope = np.polyfit(np.log(sizes), np.log(counts), 1)[0]
    return float(-slope)


def asymmetry_index(image: np.ndarray, mask: np.ndarray) -> float:
    a = align_to_axes(image, mask)
    m = a["mask_rot"]
    area = m.sum()
    # The centroid sits at the exact canvas centre, so flipping the array mirrors about the axes.
    d_major = (m ^ m[::-1, :]).sum()
    d_minor = (m ^ m[:, ::-1]).sum()
    return float(0.5 * (d_major + d_minor) / area)


def ellipticity(mask: np.ndarray) -> float:
    mo = central_moments(mask)
    A1 = (mo["m20"] * mo["m02"] - mo["m11"] ** 2) / float(mo["area"]) ** 4
    k = 16 * np.pi ** 2
    return float(k * A1 if A1 <= 1 / k else 1 / (k * A1))


def circularity(mask: np.ndarray) -> float:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    mo = central_moments(mask)
    d = np.hypot(c[:, 0] - mo["cx"], c[:, 1] - mo["cy"])
    return float(d.mean() / d.std()) if d.std() > 0 else np.inf


def geometry(image: np.ndarray, mask: np.ndarray, params: dict = PARAMS) -> dict:
    fd = fractal_dimension(mask, params["fd_box_sizes"])
    AI = asymmetry_index(image, mask)
    S1 = ellipticity(mask)
    S2 = circularity(mask)
    if S1 > params["geom_S1"] and AI > params["geom_AI_3"]:
        score, rule = 3, "S1&AI"
    elif S2 < params["geom_S2"] and AI > params["geom_AI_2"]:
        score, rule = 2, "S2&AI"
    elif fd > params["geom_fd"]:
        score, rule = 2, "fd"
    else:
        score, rule = 0, "none"
    return {"geom": score, "geom_rule": rule, "fd": fd, "AI": AI, "S1": S1, "S2": S2}


# --------------------------------------------------------------------------
def structures(image: np.ndarray, mask: np.ndarray, image_raw: np.ndarray | None = None,
               params: dict = PARAMS) -> dict:
    """D score and its parts. ``image`` is the median-filtered image, ``image_raw`` the unfiltered one."""
    net = pigment_network(image if image_raw is None else image_raw, mask, params)
    veil = blue_white_veil(image, mask, params)
    geo = geometry(image, mask, params)
    out = {"D": net["network"] + veil["veil"] + geo["geom"]}
    out.update(net)
    out.update(veil)
    out.update(geo)
    return out
