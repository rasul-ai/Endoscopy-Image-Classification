"""
Build data/severity/manifest.csv: one row per image, with its label set, group and fold.

    python scripts/severity/build_manifest.py --datasets ../dataset

Expects under --datasets:
    hyper-kvasir-labeled-images/   HyperKvasir labelled images
    Gastrovision/                  GastroVision
    LIMUC/{train_and_validation_sets,test_set}/   LIMUC split archives, extracted

Rules
  * HyperKvasir: near-duplicates (256-bit dHash distance <= 20) form one group; 5 folds keep groups whole.
  * LIMUC: the group is the patient. The official test patients are never used for training
    (fold = "test"); the other patients are divided into 5 folds.
  * GastroVision: images that nearly duplicate a HyperKvasir image are removed. Half of the
    rest (whole groups) is reserved as an external test; the other half may be used in training.
  * An image filed under two neighbouring grades keeps both as its label set.
"""
import argparse
import csv
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from severity.labels import CLASS15_NAMES, LABEL_SETS

N_FOLDS = 5
DHASH_LIMIT = 20
FIELDS = ["path", "source", "label", "class15", "group", "fold"]

GASTROVISION = {
    "Esophagitis": "esophagitis-ungraded",
    "Gastroesophageal_junction_normal z-line": "z-line",
    "Dyed-lifted-polyps": "dyed-lifted-polyps",
    "Dyed-resection-margins": "dyed-resection-margins",
    "Colon polyps": "polyps",
    "Cecum": "cecum",
    "Pylorus": "pylorus",
    "Retroflex rectum": "retroflex-rectum",
}


def fingerprint(path):
    """dHash (256 bits) and a hash of the decoded pixels."""
    with Image.open(path) as im:
        pixels = hashlib.md5(im.convert("RGB").tobytes()).hexdigest()
        a = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel(), pixels


def distances(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    return a @ (1 - b).T + (1 - a) @ b.T


def duplicate_groups(bits):
    near = distances(bits, bits) <= DHASH_LIMIT
    return connected_components(csr_matrix(near), directed=False)[1]


def folds(labels, groups, seed=0):
    out = np.empty(len(labels), dtype=int)
    split = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(split.split(np.zeros(len(labels)), labels, groups)):
        out[test] = k
    return out


def hyperkvasir(root, splits):
    """The 10,553 images of the 15-class task; UC keeps its original six labels."""
    where = {}
    for d, _, files in os.walk(os.path.join(root, "hyper-kvasir-labeled-images")):
        for f in files:
            if f.lower().endswith(".jpg"):
                where[f] = os.path.join(d, f)
    rows = []
    for split in ("train", "val", "test"):
        with open(os.path.join(splits, f"{split}.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                path, label = where[r["filename"]], r["class"]
                if label.startswith("ulcerative-colitis"):
                    label = "uc-" + os.path.basename(os.path.dirname(path)).split("grade-")[1]
                rows.append({"path": path, "source": "hyperkvasir", "label": label, "class15": r["class"]})
    return rows


def limuc(root):
    rows = []
    for part in ("train_and_validation_sets", "test_set"):
        base = os.path.join(root, "LIMUC", part)
        for grade in range(4):
            d = os.path.join(base, f"Mayo {grade}")
            for f in sorted(os.listdir(d)):
                m = re.fullmatch(r"UC_patient_(\d+)_\d+\.bmp", f)
                if m:
                    rows.append({"path": os.path.join(d, f), "source": "limuc", "label": f"uc-{grade}", "class15": "",
                                 "group": f"limuc-patient-{m[1]}", "fold": "test" if part == "test_set" else None})
    return rows


def merge_identical(rows, pixels):
    """Identical images filed under different UC grades become one row allowing the whole range."""
    same = defaultdict(list)
    for r, p in zip(rows, pixels):
        same[p].append(r)
    out, conflicts, repeats = [], [], 0
    for copies in same.values():
        labels = {r["label"] for r in copies}
        keep = dict(copies[0])
        repeats += len(copies) - 1
        if len(labels) > 1:
            grades = sorted({int(g) for lab in labels for g in re.findall(r"\d", lab)})
            keep["label"] = f"uc-{grades[0]}-{grades[-1]}"
            if keep["label"] not in LABEL_SETS:
                raise SystemExit(f"identical images with distant grades: {[r['path'] for r in copies]}")
            conflicts.append([os.path.basename(r["path"]) + ":" + r["label"] for r in copies])
        out.append(keep)
    return out, conflicts, repeats


def gastrovision(root):
    rows = []
    for folder, label in GASTROVISION.items():
        d = next(p for p, dirs, _ in os.walk(os.path.join(root, "Gastrovision")) if folder in dirs)
        for f in sorted(os.listdir(os.path.join(d, folder))):
            rows.append({"path": os.path.join(d, folder, f), "source": "gastrovision", "label": label,
                         "class15": label if label in CLASS15_NAMES else ""})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="../dataset")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="data/severity/manifest.csv")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    hk, li, gv = hyperkvasir(args.datasets, args.splits), limuc(args.datasets), gastrovision(args.datasets)
    with Pool(args.workers) as pool:
        prints = pool.map(fingerprint, [r["path"] for r in hk + li + gv], chunksize=64)
    bits = np.array([p[0] for p in prints])
    pixels = [p[1] for p in prints]
    a, b = len(hk), len(hk) + len(li)

    # HyperKvasir
    g = duplicate_groups(bits[:a])
    for r, gi, k in zip(hk, g, folds([r["class15"] for r in hk], g)):
        r["group"], r["fold"] = f"hk-{gi}", str(k)
    sizes = np.bincount(g)
    print(f"HyperKvasir: {a} images, {len(sizes)} groups, {(sizes[g] > 1).sum()} images in groups of 2 or more")

    # LIMUC
    li, conflicts, repeats = merge_identical(li, pixels[a:b])
    train = [r for r in li if r["fold"] is None]
    for r, k in zip(train, folds([r["label"] for r in train], [r["group"] for r in train])):
        r["fold"] = str(k)
    print(f"LIMUC: {len(li)} distinct images, {len({r['group'] for r in li})} patients; "
          f"{repeats} exact repeats merged, {len(conflicts)} of them filed under two grades: {conflicts}")
    cross = (distances(bits[a:b], bits[:a]).min(1) <= DHASH_LIMIT).sum()
    print(f"LIMUC images nearly identical to a HyperKvasir image: {cross}")

    # GastroVision
    fresh = distances(bits[b:], bits[:a]).min(1) > DHASH_LIMIT
    gv, gbits = [r for r, ok in zip(gv, fresh) if ok], bits[b:][fresh]
    g = duplicate_groups(gbits)
    half = StratifiedGroupKFold(2, shuffle=True, random_state=0)
    _, test = next(half.split(gbits, [r["label"] for r in gv], g))
    test = set(test.tolist())
    for i, (r, gi) in enumerate(zip(gv, g)):
        r["group"], r["fold"] = f"gv-{gi}", "test" if i in test else "train"
    print(f"GastroVision: {len(gv)} images kept, {(~fresh).sum()} removed as HyperKvasir near-duplicates")

    rows = hk + li + gv
    where = defaultdict(set)
    for r in rows:
        where[r["group"]].add(r["fold"])
    leaks = [k for k, v in where.items() if len(v) > 1]
    assert not leaks, f"groups in more than one fold: {leaks[:5]}"
    assert all(r["label"] in LABEL_SETS for r in rows)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows({**r, "path": os.path.relpath(r["path"], args.datasets)} for r in rows)
    print(f"Wrote {args.out}: {len(rows)} rows")
    for s in ("hyperkvasir", "limuc", "gastrovision"):
        table = defaultdict(Counter)
        for r in rows:
            if r["source"] == s:
                table[r["label"]][r["fold"]] += 1
        print(f"\n{s}")
        for label in sorted(table):
            print(f"  {label:24s}", dict(sorted(table[label].items())))


if __name__ == "__main__":
    main()
