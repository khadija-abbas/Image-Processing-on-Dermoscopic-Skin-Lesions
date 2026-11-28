"""Paths, paper parameters and the image / mask / label loader.

Reference: Kasmi & Mokrani (2016), "Classification of malignant melanoma and
benign skin lesions: implementation of automatic ABCD rule", IET Image
Processing 10(6), 448-455. Section numbers in comments refer to that paper.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = REPO_ROOT / "preprocessed_no_clahe"        # hair removed, no CLAHE
MASK_ROOT = REPO_ROOT / "segmentation_5000_images"     # <method>/<ISIC_id>.png
LABELS_FILE = REPO_ROOT / "ima_metadata_2026-10-22.csv"
LABEL_COLUMN = "diagnosis_1"
OUTPUT_DIR = REPO_ROOT / "abc_features" / "output"

MASK_METHODS = ("ensemble", "selected", "otsu", "grabcut", "active_contour")
DEFAULT_METHOD = "ensemble"

# --------------------------------------------------------------------------
# Paper parameters (all thresholds in one place)
# --------------------------------------------------------------------------
PARAMS = {
    # Pre-processing (Section 2.1, Section 5: images were ~712 x 454)
    "work_max_side": 712,           # longest side after resizing
    "median_ksize": 11,             # 11 x 11 median filter

    # A: asymmetry (Section 4.1)
    "block_size": 20,               # 20 x 20 pixel blocks
    "block_min_inside": 0.75,       # block kept if >= 75 % inside the lesion
    "colour_jnd": 6.0,              # Delta E (L*a*b*) <= 6 -> colour-symmetric block pair
    "brightness_frac": 0.03,        # |mean L half1 - half2| < 3 % of mean lesion L
    "shape_frac": 0.02,             # |area half1 - half2| < 2 % of lesion area

    # B: border (Section 4.2)
    "n_octants": 8,                 # eight 45-degree slices
    "spline_order": 3,              # third-order polynomial fit per slice
    "border_err_frac": 0.05,        # irregular if RMS error > 0.05 * length(sub-contour)

    # C: colour (Section 4.3, Fig. 9), RGB reference colours
    "colours": {
        "white":       (197, 188, 217),
        "black":       (41, 31, 30),
        "red":         (118, 21, 17),
        "light_brown": (163, 82, 16),
        "dark_brown":  (135, 44, 5),
        "blue_grey":   (113, 108, 139),
    },
    "colour_T": 0.4,                # distance threshold ...
    "colour_T_ref": 0.7783,         # ... relative to the paper's white-black distance
    "colour_min_frac": 0.05,        # colour present if > 5 % of lesion pixels
    # Not in the paper: tighter variant (C_tight). The paper's T (~149 RGB) assigns
    # every pixel and flags blue-grey in almost every lesion (pale rim). Delta E < 30
    # in L*a*b* (~ the white / blue-grey reference distance, 31) was the best of a
    # sweep over RGB / Lab thresholds +- skin rejection on 50 + 50 images (seed 1).
    "colour_tight": {"space": "lab", "T": 30.0, "skin_T": None},

    # D: dermoscopic structures (Section 4.4)
    # 4.4.1 pigment network: Laws masks on 20 x 20 greyscale blocks
    "laws_L": (1, 2, 1),
    "laws_E": (-1, 2, -1),
    "network_TL1": 90_000,          # WL > TL1
    "network_TL2": 90_000,          # WE > TL2
    "network_TL3": 45,              # mean R > TL3
    "network_TL4": 55,              # (mean R + mean G) / 2 > TL4
    "network_min_frac": 0.10,       # NOT in the paper: lesion has a network if >= 10 % of blocks do
    # 4.4.2 blue-white veil (Fig. 10 tree on lesion-average colour)
    "veil_F3": 0.2,                 # F3 = B / (R + G + B) must be > 0.2
    "veil_F10_hi": -30,             # F10 = R_lesion - R_skin must be <= -30 ...
    "veil_F10_lo": -180,            # ... and > -180
    "skin_ring": (5, 20),           # skin = ring 5..20 px outside the lesion
    # 4.4.3 geometry classifier (Fig. 12)
    "fd_box_sizes": (2, 4, 8, 16, 32, 64),
    "geom_S1": 0.85, "geom_AI_3": 0.4,     # S1 > 0.85 and AI > 0.4   -> 3
    "geom_S2": 0.85, "geom_AI_2": 0.55,    # S2 < 0.85 and AI > 0.55  -> 2
    "geom_fd": 1.0,                        # fd > 1                   -> 2, else 0

    # Total dermoscopy score, eq. (1), and the paper's cut-offs
    "tds_weights": {"A": 1.3, "B": 0.1, "C": 0.5, "D": 0.5},
    "tds_benign_below": 4.75,       # TDS < 4.75 benign
    "tds_malignant_above": 5.45,    # TDS > 5.45 melanoma; in between suspicious
}


# --------------------------------------------------------------------------
# Labels and ids
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_labels() -> dict:
    """Return {ISIC_id: 'benign' | 'malignant'}; other diagnoses are left out."""
    df = pd.read_csv(LABELS_FILE, usecols=["isic_id", LABEL_COLUMN])
    df = df.drop_duplicates("isic_id")
    ids = df["isic_id"].astype(str).str.strip().str.upper()
    labels = df[LABEL_COLUMN].astype(str).str.strip().str.lower()
    keep = labels.isin(["benign", "malignant"])
    return dict(zip(ids[keep], labels[keep]))


def list_ids(method: str = DEFAULT_METHOD) -> list[str]:
    """Sorted ISIC ids that have a mask for ``method``."""
    mask_dir = MASK_ROOT / method
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask folder not found: {mask_dir}")
    return sorted(p.stem for p in mask_dir.glob("*.png"))


# --------------------------------------------------------------------------
# Mask helpers
# --------------------------------------------------------------------------
def largest_component_filled(mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected component and fill its holes."""
    lab, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    biggest = lab == (int(np.argmax(sizes)) + 1)
    return ndi.binary_fill_holes(biggest)


def _resize_to_max_side(shape_hw, max_side: int) -> tuple[int, int, float]:
    h, w = shape_hw
    scale = min(1.0, max_side / max(h, w))
    return max(1, round(w * scale)), max(1, round(h * scale)), scale


# --------------------------------------------------------------------------
# Principal axes (Section 4.1, eqs. 7-9)
# --------------------------------------------------------------------------
def central_moments(mask: np.ndarray) -> dict:
    """Centroid (cx, cy) and second-order central moments of a binary mask.

    Image coordinates: x = column (to the right), y = row (downwards).
    """
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    dx, dy = xs - cx, ys - cy
    return {
        "cx": float(cx), "cy": float(cy), "area": int(xs.size),
        "m20": float((dx * dx).sum()), "m02": float((dy * dy).sum()),
        "m11": float((dx * dy).sum()),
    }


def principal_angle(mask: np.ndarray) -> float:
    """Slant angle phi0 (radians) of the major principal axis, eq. (9).

    phi0 = 0.5 * atan(2 m11 / (m20 - m02)); atan2 picks the branch of the
    major axis (largest second moment). Measured from the +x axis towards +y
    (i.e. clockwise on screen, because y points down).
    """
    m = central_moments(mask)
    return 0.5 * np.arctan2(2.0 * m["m11"], m["m20"] - m["m02"])


def align_to_axes(image: np.ndarray, mask: np.ndarray) -> dict:
    """Rotate image and mask by -phi0 about the lesion centroid.

    After rotation the major principal axis is horizontal and the minor axis
    vertical, both crossing at the centroid, which is moved to the centre of a
    square canvas large enough that nothing is clipped.

    Returns image_rot, mask_rot, the centroid on the new canvas (cx, cy),
    the angle (phi0 rad / deg), the original centroid and the 2x3 affine matrix.
    """
    m = central_moments(mask)
    phi = principal_angle(mask)
    h, w = mask.shape
    side = int(np.ceil(np.hypot(h, w))) + 2
    side += 1 - side % 2              # odd side -> the centroid lands on an exact pixel
    c_new = (side - 1) // 2

    # cv2 positive angle = counter-clockwise on screen, which undoes phi.
    M = cv2.getRotationMatrix2D((m["cx"], m["cy"]), np.degrees(phi), 1.0)
    M[0, 2] += c_new - m["cx"]
    M[1, 2] += c_new - m["cy"]

    image_rot = cv2.warpAffine(image, M, (side, side), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask_rot = cv2.warpAffine(mask.astype(np.uint8) * 255, M, (side, side),
                              flags=cv2.INTER_LINEAR, borderValue=0) > 127
    mask_rot = largest_component_filled(mask_rot)

    return {
        "image_rot": image_rot, "mask_rot": mask_rot,
        "cx": c_new, "cy": c_new,
        "phi_rad": float(phi), "phi_deg": float(np.degrees(phi)),
        "centroid_orig": (m["cx"], m["cy"]), "M": M,
    }


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------
def load_lesion(isic_id: str, method: str = DEFAULT_METHOD, params: dict = PARAMS) -> dict:
    """Load one lesion ready for ABC feature extraction.

    Returns a dict with:
      image  : RGB uint8, resized to ``work_max_side`` and median filtered (11 x 11)
      image_raw : the same image before the median filter (used for pigment network)
      mask   : bool, same size, largest component with holes filled
      label  : 'benign' | 'malignant' | None (not in the benign/malignant set)
      scale  : resize factor applied to the preprocessed image
      orig_shape, image_path, mask_path
    """
    isic_id = isic_id.strip().upper()
    image_path = IMAGE_DIR / f"{isic_id}.png"
    mask_path = MASK_ROOT / method / f"{isic_id}.png"

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw_mask is None:
        raise FileNotFoundError(f"Mask not found or unreadable: {mask_path}")

    orig_shape = bgr.shape[:2]
    new_w, new_h, scale = _resize_to_max_side(orig_shape, params["work_max_side"])

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    bgr = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    # Mask may come at a different resolution: resize straight to the image size.
    mask = cv2.resize(raw_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR) > 127

    # Unfiltered copy: the 11 x 11 median would wipe out fine pigment-network texture.
    raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    bgr = cv2.medianBlur(bgr, params["median_ksize"])
    mask = largest_component_filled(mask)
    if not mask.any():
        raise ValueError(f"Empty mask for {isic_id} ({method})")

    return {
        "isic_id": isic_id,
        "image": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        "image_raw": raw_rgb,
        "mask": mask,
        "label": load_labels().get(isic_id),
        "scale": scale,
        "orig_shape": orig_shape,
        "image_path": image_path,
        "mask_path": mask_path,
    }


def sample_ids(method: str = DEFAULT_METHOD, n: int = 10, seed: int = 0) -> list[str]:
    """``n`` random benign + ``n`` random malignant ids that have a mask for ``method``."""
    rng = np.random.default_rng(seed)
    labels = load_labels()
    ids = list_ids(method)
    out = []
    for lab in ("benign", "malignant"):
        pool = [i for i in ids if labels.get(i) == lab]
        out += [str(i) for i in rng.choice(pool, size=min(n, len(pool)), replace=False)]
    return out
