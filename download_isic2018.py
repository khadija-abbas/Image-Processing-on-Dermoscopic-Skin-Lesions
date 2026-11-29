"""
Download the ISIC 2018 (Task 1-2) images from the ISIC Archive, optionally keeping
only the ones that are also in IMA++ (collection 482).

Outputs
  Images_2018/<isic_id>.jpg     the images
  isic2018_manifest.csv         isic_id, split, in_ima, benign_malignant, diagnosis_1
  isic2018_ids.txt              one ISIC id per line (handy for pandas .isin())

Run:  pip install requests
      python download_isic2018.py
"""
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

# ---------------- settings ----------------
# ISIC Archive collection ids for the 2018 challenge, Task 1-2.
# 62 / 64 were confirmed on the archive. 63 is expected to be Training (2,594 images);
# the script prints each count so you can verify it.
COLLECTIONS = {
    "training":   63,
    "validation": 62,
    "test":       64,
}
EXPECTED_COUNTS = {"training": 2594, "validation": 100, "test": 1000}

ONLY_IN_IMA_PLUS_PLUS = True   # True: keep only 2018 images that are also in IMA++
IMA_COLLECTION_ID     = 482

DOWNLOAD     = True            # False = only build the manifest / id list (no images)
OUT_DIR      = "Images_2018"
ALSO_CHECK   = ["Images"]      # folders you already have; images found there are skipped
SIZE         = "full"          # or "thumbnail_256" for small, fast files
WORKERS      = 8
PAGE_LIMIT   = 100
# -------------------------------------------

API = "https://api.isic-archive.com/api/v2/images/search/"
session = requests.Session()


def get_json(url, params=None, tries=4):
    for attempt in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def list_collection(collection_id, label=""):
    """Return a list of dicts for every image in a collection."""
    url, params, items = API, {"collections": collection_id, "limit": PAGE_LIMIT}, []
    while url:
        data = get_json(url, params)
        for img in data["results"]:
            clin = (img.get("metadata") or {}).get("clinical") or {}
            files = img.get("files") or {}
            items.append({
                "isic_id": img["isic_id"],
                "url": (files.get(SIZE) or files.get("full") or {}).get("url"),
                "benign_malignant": clin.get("benign_malignant", ""),
                "diagnosis_1": clin.get("diagnosis_1", ""),
            })
        url = data.get("next")
        params = None  # 'next' already contains the query string
        print(f"  [{label or collection_id}] collected {len(items)}", end="\r")
    print()
    return items


def already_have(isic_id):
    for d in [OUT_DIR] + ALSO_CHECK:
        if os.path.exists(os.path.join(d, f"{isic_id}.jpg")):
            return True
    return False


def download(item):
    isic_id, url = item["isic_id"], item["url"]
    if not url:
        return f"failed: {isic_id} (no url)"
    if already_have(isic_id):
        return "skipped"
    path = os.path.join(OUT_DIR, f"{isic_id}.jpg")
    for _ in range(3):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(path + ".part", "wb") as f:
                    for chunk in r.iter_content(8192):
                        f.write(chunk)
            os.replace(path + ".part", path)
            return "ok"
        except Exception:
            time.sleep(1)
    return f"failed: {isic_id}"


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) list the 2018 images
    all_items = {}   # isic_id -> item (with split)
    for split, cid in COLLECTIONS.items():
        print(f"Listing 2018 {split} (collection {cid})")
        items = list_collection(cid, split)
        exp = EXPECTED_COUNTS.get(split)
        flag = "" if exp is None or len(items) == exp else f"  <-- expected {exp}, check collection id!"
        print(f"  {split}: {len(items)} images{flag}")
        for it in items:
            it["split"] = split
            all_items.setdefault(it["isic_id"], it)

    # 2) optionally intersect with IMA++
    ima_ids = set()
    if ONLY_IN_IMA_PLUS_PLUS:
        print(f"Listing IMA++ (collection {IMA_COLLECTION_ID}) for the intersection")
        ima_ids = {it["isic_id"] for it in list_collection(IMA_COLLECTION_ID, "IMA++")}
        print(f"  IMA++ images: {len(ima_ids)}")

    selected = [it for it in all_items.values()
                if not ONLY_IN_IMA_PLUS_PLUS or it["isic_id"] in ima_ids]
    print(f"\n2018 images total: {len(all_items)}")
    if ONLY_IN_IMA_PLUS_PLUS:
        print(f"2018 images also in IMA++: {len(selected)}")

    # 3) write manifest + id list
    with open("isic2018_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["isic_id", "split", "in_ima", "benign_malignant", "diagnosis_1"])
        for it in selected:
            w.writerow([it["isic_id"], it["split"], it["isic_id"] in ima_ids,
                        it["benign_malignant"], it["diagnosis_1"]])
    with open("isic2018_ids.txt", "w") as f:
        f.write("\n".join(it["isic_id"] for it in selected) + "\n")
    print("Wrote isic2018_manifest.csv and isic2018_ids.txt")

    # 4) download
    if DOWNLOAD:
        with ThreadPoolExecutor(WORKERS) as ex:
            results = list(ex.map(download, selected))
        print("Done.", results.count("ok"), "downloaded,",
              results.count("skipped"), "skipped,",
              sum(r.startswith("failed") for r in results), "failed")
        for r in results:
            if r.startswith("failed"):
                print("  ", r)
