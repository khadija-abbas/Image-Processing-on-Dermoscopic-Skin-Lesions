"""Step 6: extract A, B, C (and D) for every image that has a mask and write one CSV.

    python extract_abc.py                         # all images, ensemble masks
    python extract_abc.py --limit 50              # quick test
    python extract_abc.py --method selected       # other segmentation method
    python extract_abc.py --workers 4             # parallel processes
    python extract_abc.py --overwrite             # start again instead of resuming

Output: output/abc_features_<method>.csv (one row per image) and
        output/abc_failures_<method>.csv (images that raised an error).
Re-running resumes: images already in the CSV are skipped.
"""
from __future__ import annotations

import argparse
import os
import time
import traceback
from multiprocessing import Pool

import pandas as pd

from abcfeat.asymmetry import asymmetry
from abcfeat.border import border
from abcfeat.colour import colour
from abcfeat.structures import structures
from abcfeat.utils import DEFAULT_METHOD, OUTPUT_DIR, PARAMS, list_ids, load_lesion

FIRST_COLS = ["isic_id", "label", "method", "A", "B", "C", "C_tight", "D",
              "TDS", "TDS_class", "TDS_ABC", "TDS_ABC_tight"]


def tds_class(tds: float, params: dict = PARAMS) -> str:
    """Paper's reading of the full TDS: benign < 4.75 <= suspicious <= 5.45 < melanoma."""
    if tds < params["tds_benign_below"]:
        return "benign"
    return "melanoma" if tds > params["tds_malignant_above"] else "suspicious"


def extract_one(args):
    """Worker: returns (row dict, None) or (None, error dict)."""
    isic_id, method = args
    try:
        d = load_lesion(isic_id, method)
        a = asymmetry(d["image"], d["mask"])
        b = border(d["image"], d["mask"])
        c = colour(d["image"], d["mask"])
        s = structures(d["image"], d["mask"], d["image_raw"])
        w = PARAMS["tds_weights"]
        tds = w["A"] * a["A"] + w["B"] * b["B"] + w["C"] * c["C"] + w["D"] * s["D"]
        row = {"isic_id": isic_id, "label": d["label"], "method": method,
               "A": a["A"], "B": b["B"], "C": c["C"], "C_tight": c.get("C_tight"), "D": s["D"],
               "TDS": tds, "TDS_class": tds_class(tds),
               "TDS_ABC": w["A"] * a["A"] + w["B"] * b["B"] + w["C"] * c["C"],
               "TDS_ABC_tight": (w["A"] * a["A"] + w["B"] * b["B"] + w["C"] * c["C_tight"]
                                 if "C_tight" in c else None),
               "orig_h": d["orig_shape"][0], "orig_w": d["orig_shape"][1], "scale": d["scale"]}
        row.update({f"A_{k}": v for k, v in a.items() if k != "A"})
        row.update({f"B_{k}": v for k, v in b.items() if k != "B"})
        row.update({f"C_{k}": v for k, v in c.items() if k not in ("C", "C_tight")})
        row.update({f"D_{k}": v for k, v in s.items() if k != "D"})
        return row, None
    except Exception as e:  # keep going; log the failure
        return None, {"isic_id": isic_id, "method": method, "error": repr(e),
                      "traceback": traceback.format_exc(limit=3)}


def append_rows(rows, path, columns):
    df = pd.DataFrame(rows)
    if columns is None:
        columns = FIRST_COLS + [c for c in df.columns if c not in FIRST_COLS]
        df.reindex(columns=columns).to_csv(path, index=False)
    else:
        df.reindex(columns=columns).to_csv(path, mode="a", header=False, index=False)
    return columns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default=DEFAULT_METHOD)
    ap.add_argument("--limit", type=int, help="only the first N images (sorted by id)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--overwrite", action="store_true", help="ignore an existing CSV and start again")
    ap.add_argument("--flush-every", type=int, default=25, help="write to the CSV every N images")
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR / f"abc_features_{args.method}.csv"
    fail_csv = OUTPUT_DIR / f"abc_failures_{args.method}.csv"

    ids = list_ids(args.method)
    if args.limit:
        ids = ids[: args.limit]

    columns, done = None, set()
    if out_csv.exists() and not args.overwrite:
        existing = pd.read_csv(out_csv, usecols=["isic_id"])
        done = set(existing["isic_id"])
        columns = list(pd.read_csv(out_csv, nrows=0).columns)
    elif out_csv.exists():
        out_csv.unlink()
    if fail_csv.exists():
        fail_csv.unlink()      # failed images are retried on every run

    todo = [i for i in ids if i not in done]
    print(f"method={args.method} | {len(ids)} images, {len(done & set(ids))} already done, "
          f"{len(todo)} to process | workers={args.workers}\n-> {out_csv}")
    if not todo:
        return

    buffer, failures, n_ok = [], [], 0
    t0 = time.time()
    jobs = [(i, args.method) for i in todo]
    pool = Pool(args.workers) if args.workers > 1 else None
    results = pool.imap_unordered(extract_one, jobs, chunksize=4) if pool else map(extract_one, jobs)
    try:
        for k, (row, err) in enumerate(results, 1):
            if row is not None:
                buffer.append(row)
                n_ok += 1
            else:
                failures.append(err)
                print(f"  FAILED {err['isic_id']}: {err['error']}")
            if len(buffer) >= args.flush_every:
                columns = append_rows(buffer, out_csv, columns)
                buffer = []
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"  {k}/{len(jobs)} done | {el / 60:.1f} min elapsed, "
                      f"~{el / k * (len(jobs) - k) / 60:.1f} min left", flush=True)
    finally:
        if buffer:
            columns = append_rows(buffer, out_csv, columns)
        if pool:
            pool.close()
            pool.join()
        if failures:
            pd.DataFrame(failures).to_csv(fail_csv, index=False)

    total = len(pd.read_csv(out_csv, usecols=["isic_id"]))
    print(f"\nDone: {n_ok} new rows, {len(failures)} failures"
          f"{f' (see {fail_csv.name})' if failures else ''}. CSV now has {total} rows.")


if __name__ == "__main__":
    main()
