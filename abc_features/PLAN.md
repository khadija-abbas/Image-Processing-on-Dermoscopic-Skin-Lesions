# ABC feature extraction: step-by-step plan

This follows Kasmi & Mokrani (2016), *Classification of malignant melanoma and benign skin lesions: implementation of automatic ABCD rule*, IET Image Processing 10(6). Only **A, B and C** are extracted. **D is left out.**

Run the steps in order and send each prompt as its own message. Check the result of each step before moving to the next.

---

## Step 1: Set up the folder and data
**Goal:** create the folder skeleton, unzip the masks, and load images, masks and labels.

> Step 1: Create the `abc_features/` skeleton (`abcfeat/__init__.py`, `abcfeat/utils.py`, `output/` gitignored). Unzip `segmentation_5000_images.zip` into the repo root. In `abcfeat/utils.py`, write a loader that takes an ISIC id and a mask method (default `ensemble`) and returns:
> - the `preprocessed_no_clahe` image,
> - the binary mask,
> - the benign/malignant label.
>
> Resize image and mask to a longest side of 712 px, apply the paper's 11×11 median filter, and keep only the largest mask component with holes filled. Put all paper thresholds in one `PARAMS` dict. Test it on 3 images and show me the shapes and labels.

**Done when:** the loader works on a few images and the paths and sizes look right.

---

## Step 2: Principal axes
**Goal:** the shared geometry that A and B both rely on.

> Step 2: In `abcfeat/utils.py`, add:
> - the centroid,
> - the principal-axis angle φ₀ = ½·atan(2m₁₁/(m₂₀−m₀₂)),
> - a function that rotates the image and mask by −φ₀ about the centroid so the axes line up with the image.
>
> Save an overlay of the mask with both axes drawn for 4 images to `output/figures/`, so I can check them.

**Done when:** the axes look right on the overlays, including elongated lesions.

---

## Step 3: A, asymmetry
**Goal:** implement §4.1 of the paper.

> Step 3: Write `abcfeat/asymmetry.py` following §4.1 of the paper, working on the rotated image and mask. Check each axis three ways:
> - **Colour:** 20×20 blocks at least 75% inside the lesion; mean L\*a\*b\* per block; mirrored pairs with ΔE ≤ 6 count as symmetric; the axis passes if symmetric pairs are the majority.
> - **Brightness:** the difference in mean L between the two halves is under 3% of the lesion's mean L.
> - **Shape:** the difference in area between the two halves is under 2% of the lesion area.
>
> An axis is symmetric only if all three pass. A = 0, 1 or 2. Return the score plus every raw measure per axis. Run it on about 20 images and show me the A distribution split by benign and malignant.

**Done when:** the A values look sensible and the raw measures are returned.

---

## Step 4: B, border
**Goal:** implement §4.2 of the paper.

> Step 4: Write `abcfeat/border.py` following §4.2:
> - Trace the contour and split it into 8 slices of 45° around the centroid, starting from the principal axis.
> - For each slice, fit a cubic polynomial to radius against angle.
> - Compute the RMS error (eq. 12). The slice is irregular if the error is more than 0.05 × the slice length.
> - B = 0 to 8.
>
> Return the per-slice errors too. Save an overlay of the slices for 4 images. Run it on about 20 images and show me the B distribution by label. If B is almost always 0 or 8, tell me and suggest how to normalise the error.

**Done when:** B values vary across images and look sensible on the overlays.

**Decision (after running it):** keep the paper's B only. Under the paper's threshold B is almost always 0 on these masks (RMS reading of eq. 12), and almost always 8 under the literal reading. No adjusted B variant is added. The raw measures (`oct*_err`, `err_rel_*`, `err_over_r_mean`, `compactness`, `edge_frac`, `B_literal`) are still written to the CSV, and the README will record this limitation.

---

## Step 5: C, colour
**Goal:** implement §4.3 of the paper.

> Step 5: Write `abcfeat/colour.py` following §4.3:
> - Use the six reference RGB colours from Fig. 9: white (197,188,217), black (41,31,30), red (118,21,17), light brown (163,82,16), dark brown (135,44,5) and blue-grey (113,108,139).
> - Compute the normalised RGB distance from each lesion pixel to each colour. Set T at the paper's ratio (0.4 against a white–black distance of 0.7783).
> - Assign each pixel to its nearest colour if that colour is within T.
> - A colour is present if it covers at least 5% of the lesion. C = 0 to 6.
>
> Return the share of each colour too. Save a colour-map figure for 4 images and show me the C distribution by label on about 20 images.

**Done when:** the colour maps look plausible.

**Decision (after running it):** the paper's T works out to about 149 in RGB units. That assigns every pixel to some colour and flags blue-grey in almost every lesion, because the pale rim sits nearest to it. Both versions are kept:
- `C`: the paper's version, unchanged.
- `C_tight`: L\*a\*b\* ΔE < 30 (`PARAMS["colour_tight"]`), the best setting in a sweep on 50 + 50 images (seed 1). AUC rose from 0.65 to 0.72 there, but on the 20-image check sample it fell from 0.745 to 0.67.

Step 7 decides between them using the full set.

---

## Step 6: Full extraction run
**Goal:** run all images and save one CSV.

> Step 6: Write `abc_features/extract_abc.py`. It should:
> - loop over every image that has a mask in `segmentation_5000_images/<method>/`,
> - compute A, B, C, the partial score 1.3A + 0.1B + 0.5C, and all raw measures,
> - write `output/abc_features_<method>.csv` with the label column,
> - support `--method`, `--limit`, `--workers`, and resume when re-run,
> - log images that fail without stopping the run.
>
> Do a `--limit 50` test, then start the full run in the background.

**Done when:** the CSV has about 1,833 rows and no failures are left unexplained.

---

## Step 7: Evaluation
**Goal:** see how well the features separate benign from malignant.

> Step 7: Write `abc_features/evaluate_abc.py` for the CSV:
> - histograms of A, B and C by label,
> - AUC for each score, for the partial score and for the main raw features,
> - sensitivity, specificity and balanced accuracy at the partial-score cut-off that best balances the two.
>
> Save the figures and a summary table to `output/`, then give me the results.

**Done when:** you have the numbers and plots to report.

---

## Step 8: Visualiser and README
**Goal:** documentation and per-image inspection.

> Step 8: Write `abc_features/visualize_abc.py`, which makes one figure per image with four panels: the axes and blocks, the border slices, the colour map, and the scores. Add `--ids` and `--mode best|worst|random`. Then write `abc_features/README.md` covering:
> - how each feature maps to the paper,
> - where I deviated from it (no D, the radius-against-angle border fit, the 712 px rescale, hair removal from preprocessing instead of Gabor filters),
> - how to run each script,
> - the results from Step 7.

**Done when:** the folder is self-explanatory.

---

## Optional Step 9: Compare segmentation methods
> Step 9: Run `extract_abc.py --method` for `selected` and `otsu` as well. Compare the AUCs against `ensemble` to see how much mask quality affects A and B.

---

## Added later: feature D (§4.4)
D was out of scope at first and was added afterwards on request. It lives in `abcfeat/structures.py`, and `check_d.py` checks it on a sample. `extract_abc.py` now also writes `D`, the full `TDS` (1.3A + 0.1B + 0.5C + 0.5D) and `TDS_class`, which applies the paper's cut-offs 4.75 and 5.45.

D = pigment network (0/1) + blue-white veil (0/1) + geometry score (0, 2 or 3). Interpretation choices, documented in the module docstring:
- **Network:** a lesion counts as having a network if at least 10% of its blocks do; the paper gives no rule for this. It runs on the image before the 11×11 median filter.
- **Veil:** the Fig. 10 tree is read as F3 > 0.2 and −180 < F10 ≤ −30.
- **Asymmetry index:** the non-overlapping area is taken as the XOR with the mirrored mask.
