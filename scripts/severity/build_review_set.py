"""
Build the blinded image set for an endoscopist.

    python scripts/severity/build_review_set.py --datasets ../dataset

Writes, under --out (not tracked by git):
    endoscopy_review.zip   send this: review.html and images with neutral names
    key.csv                KEEP PRIVATE: true file, dataset label and reason for each image

Images (UC, gastro-esophageal junction and dyed classes of HyperKvasir only)
    hard        every test image that at least two of the four published models got wrong
    conflict    near-identical UC images filed under different grades, one per group
    in-between  UC images the dataset itself labels 0-1, 1-2 or 2-3
    clear       test images all four models got right, chosen at random, for comparison
    repeats     some images appear twice, far apart, to measure the reviewer's own consistency
Only one image per near-duplicate group is used. The order is random.

The answers are for analysis only. They must not be used to train models or choose settings,
because these images are also in the cross-validation test folds. Hard images are chosen by model
errors, so their disagreement rate is NOT the error rate of the dataset.
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from severity.data import read_manifest
from severity.labels import LABEL_SETS

MODELS = ("cgle", "resnet50", "divgi", "balanced_mixup")
FAMILIES = ("uc", "egj", "dyed")
CLEAR = {"ulcerative-colitis-mild": 5, "ulcerative-colitis-severe": 5, "z-line": 3, "esophagitis-a": 3,
         "esophagitis-b-d": 3, "dyed-lifted-polyps": 4, "dyed-resection-margins": 4}
IN_BETWEEN = {"uc-0-1": 3, "uc-1-2": 3, "uc-2-3": 3}
REPEATS = {"uc": 4, "egj": 4, "dyed": 2}
MIN_GAP = 30


def select(rows, predictions, rng):
    """Rows with a `reason` and `wrong` (number of models in error), one per duplicate group."""
    rows = [{**r, "family": LABEL_SETS[r["label"]][0][0]} for r in rows if r["source"] == "hyperkvasir"]
    rows = [r for r in rows if r["family"] in FAMILIES]
    for r in rows:
        p = predictions.get(os.path.basename(r["path"]))
        r["wrong"] = sum(p[m] != p["class15"] for m in MODELS) if p else ""
    rng.shuffle(rows)
    groups = defaultdict(set)
    for r in rows:
        groups[r["group"]].add(r["label"])
    chosen, used = [], set()

    def take(pool, reason, n=None):
        for r in pool:
            if n == 0:
                return
            if r["group"] not in used:
                used.add(r["group"])
                chosen.append({**r, "reason": reason})
                n = n if n is None else n - 1
        if n:
            raise SystemExit(f"{reason}: {n} images short")

    take([r for r in rows if len(groups[r["group"]]) > 1], "conflict")
    take(sorted((r for r in rows if r["wrong"] != "" and r["wrong"] >= 2), key=lambda r: -r["wrong"]), "hard")
    for label, n in IN_BETWEEN.items():
        take([r for r in rows if r["label"] == label], "in-between", n)
    for c, n in CLEAR.items():
        take([r for r in rows if r["class15"] == c and r["wrong"] == 0], "clear", n)
    return chosen


def arrange(chosen, rng):
    """Random order with repeats at least MIN_GAP images after the first showing."""
    order = [dict(r, repeat_of="") for r in chosen]
    rng.shuffle(order)
    early = order[:len(order) - MIN_GAP]
    for family, n in REPEATS.items():
        for r in rng.sample([r for r in early if r["family"] == family], n):
            first = next(i for i, x in enumerate(order) if x["path"] == r["path"])
            order.insert(rng.randint(first + MIN_GAP, len(order)), dict(r, repeat_of=r["path"]))
    first_id = {}
    for i, r in enumerate(order, 1):
        r["id"] = f"R{i:03d}"
        r["repeat_of"] = first_id[r["path"]] if r["repeat_of"] else ""
        first_id.setdefault(r["path"], r["id"])
    return order


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="../dataset")
    ap.add_argument("--manifest", default="data/severity/manifest.csv")
    ap.add_argument("--predictions", default="data/severity/test_predictions.csv")
    ap.add_argument("--out", default="runs/severity/review")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists. A new set would not match answers already collected; "
                         "move the folder or choose another --out.")

    rng = random.Random(args.seed)
    with open(args.predictions, newline="") as fh:
        predictions = {r["filename"]: r for r in csv.DictReader(fh)}
    order = arrange(select(read_manifest(args.manifest), predictions, rng), rng)

    folder = os.path.join(args.out, "endoscopy_review")
    os.makedirs(os.path.join(folder, "images"))
    for r in order:
        # saved again so that no metadata or original name travels with the image
        with Image.open(os.path.join(args.datasets, r["path"])) as im:
            im.convert("RGB").save(os.path.join(folder, "images", r["id"] + ".jpg"), quality=95, subsampling=0)
    name = f"hk-seed{args.seed}-n{len(order)}"
    with open(os.path.join(ROOT, "severity", "review", "form.html"), encoding="utf-8") as fh:
        page = fh.read()
    page = page.replace("/*ITEMS*/[]", json.dumps([[r["id"], r["family"]] for r in order])).replace("/*SET*/", name)
    with open(os.path.join(folder, "review.html"), "w", encoding="utf-8") as fh:
        fh.write(page)
    with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write("1. Extract the whole zip file.\n2. Open review.html in Chrome, Edge or Firefox. No internet is needed.\n"
                 "3. Answer the images. You can stop and continue later in the same browser.\n"
                 "4. Download the answer file and send it back.\n\n"
                 "Images: HyperKvasir dataset (Borgli et al., 2020, doi 10.1038/s41597-020-00622-y), CC BY 4.0.\n"
                 "They were saved again as JPEG and renamed.\n")
    shutil.make_archive(folder, "zip", args.out, "endoscopy_review")
    fields = ["set", "id", "family", "reason", "label", "class15", "wrong", "repeat_of", "path"]
    with open(os.path.join(args.out, "key.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "set": name} for r in order)

    print(f"{len(order)} views of {len({r['path'] for r in order})} images")
    for k, n in sorted(Counter((r["family"], r["reason"] if not r["repeat_of"] else "repeat") for r in order).items()):
        print(f"  {k[0]:5s} {k[1]:11s} {n}")
    print(f"Send:         {folder}.zip ({os.path.getsize(folder + '.zip') / 1e6:.0f} MB)\n"
          f"Keep private: {os.path.join(args.out, 'key.csv')}")


if __name__ == "__main__":
    main()
