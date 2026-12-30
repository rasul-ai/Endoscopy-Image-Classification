"""
Evaluate configurations on the pooled out-of-fold test predictions, and compare them in pairs.

    python scripts/severity/evaluate.py runs/severity/hk_only runs/severity/limuc_shared

Each argument is a folder with fold0..fold4 written by train.py. The first is the reference.
Referral thresholds and grade ranges are set on each fold's validation images only.

Grading agreement is measured inside the true finding: "given that this is UC, which grade?".
It uses exact grades only, because an in-between label has no single right answer.
A model trained with --only is compared on its own scale; it has no 15-class or referral result.

Grade ranges (90% target) are given for two rules: growing towards the likelier neighbour, and the
rule of OCP-PLL (Ju et al. 2027), which grows by equal steps to both sides.

--external reads the reserved outside tests instead (train.py --external). The five fold
models are averaged. Look at these once, for the final models.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from severity.labels import (CLASS15_MATRIX, CLASS15_NAMES, FINDING_SLICE, FINDINGS, LABEL_SETS, LEAF_INDEX, ORDINAL,
                             is_exact)
from severity.metrics import (RANGE_SCORES, calibrate_ranges, grade_mae, grade_ranges, macro_f1, paired_bootstrap, qwk,
                              referral_report, referral_threshold)

K15 = len(CLASS15_NAMES)
EGJ15 = [CLASS15_NAMES.index(c) for c in ("z-line", "esophagitis-a", "esophagitis-b-d")]


def load(folder, fold, part):
    z = np.load(os.path.join(folder, f"fold{fold}", f"predictions_{part}.npz"))
    d = {k: z[k] for k in z.files}
    d["flat"] = str(d["kind"]) == "flat"
    d["p15"] = d["probs"] if d["flat"] else d["probs"] @ CLASS15_MATRIX.numpy().T
    d["y15"] = np.array([CLASS15_NAMES.index(c) if c else -1 for c in d["class15"]])
    return d


def grading(d, finding):
    """(row numbers, true grade, grade probabilities) for images of `finding` with an exact grade.

    None if the model cannot name these grades: a flat 15-class model has no Mayo 0-3 output.
    """
    if d["flat"]:
        if finding == "uc":
            return None
        p = d["p15"][:, EGJ15]
    else:
        p = d["probs"][:, FINDING_SLICE[finding]]
    if str(d["only"]) not in ("", finding):
        return None
    first = FINDING_SLICE[finding].start
    rows, y = [], []
    for i, label in enumerate(d["label"]):
        leaves = LABEL_SETS[str(label)]
        if leaves[0][0] == finding and is_exact(str(label)):
            rows.append(i)
            y.append(LEAF_INDEX[leaves[0]] - first)
    p = p[rows]
    return np.array(rows, int), np.array(y, int), p / p.sum(1, keepdims=True)


def collect(folder):
    out = {"name": os.path.basename(os.path.normpath(folder)), "grade": {}}
    folds = [(load(folder, k, "val"), load(folder, k, "test")) for k in range(5)]
    for key in ("path", "group", "y15", "p15"):
        out[key] = np.concatenate([t[key] for _, t in folds])
    out["only"] = str(folds[0][1]["only"])
    out["pred"] = out["p15"].argmax(1)
    if len(set(out["path"])) != len(out["path"]):
        raise SystemExit(f"{folder}: an image is tested in more than one fold")
    out["f1_folds"] = [macro_f1(t["y15"], t["p15"].argmax(1), K15) for _, t in folds]
    out["referral"] = {}
    for rate in () if out["only"] else (0.05, 0.10, 0.20):
        r = [referral_report(t["p15"].argmax(1) == t["y15"], t["p15"].max(1),
                             referral_threshold(v["p15"].max(1), rate)) for v, t in folds]
        out["referral"][rate] = {k: np.mean([x[k] for x in r]) for k in r[0]}
    for f in ORDINAL:
        parts = []
        for v, t in folds:
            gv, gt = grading(v, f), grading(t, f)
            if gt is None:
                break
            ranges = [x for s in RANGE_SCORES for x in grade_ranges(gt[2], calibrate_ranges(gv[2], gv[1], score=s), s)]
            parts.append((t["path"][gt[0]], t["group"][gt[0]], gt[1], gt[2].argmax(1), *ranges))
        if parts:
            out["grade"][f] = [np.concatenate(x) for x in zip(*parts)]
    return out


def aligned(a_paths, b_paths):
    where = {p: i for i, p in enumerate(b_paths)}
    if set(where) != set(a_paths):
        raise SystemExit("the two configurations were not tested on the same images")
    return np.array([where[p] for p in a_paths])


def external(folder):
    """Mean of the five fold models on the reserved outside images."""
    folds = [load(folder, k, "external") for k in range(5)]
    first = folds[0]
    if any((f["path"] != first["path"]).any() for f in folds):
        raise SystemExit(f"{folder}: folds predicted different outside images")
    first["probs"] = np.mean([f["probs"] for f in folds], 0)
    first["p15"] = np.mean([f["p15"] for f in folds], 0)
    out = {"name": os.path.basename(os.path.normpath(folder))}
    rows = grading(first, "uc")
    if rows is not None:
        i, y, p = rows
        keep = first["source"][i] == "limuc"
        out["limuc"] = (first["path"][i][keep], first["group"][i][keep], y[keep], p[keep].argmax(1))
    gv = (first["source"] == "gastrovision") & (first["y15"] >= 0)
    if gv.any():
        out["gastrovision"] = (first["path"][gv], first["group"][gv], first["y15"][gv], first["p15"][gv].argmax(1))
    return out


def report_external(folders):
    results = [external(f) for f in folders]
    tests = (("limuc", "LIMUC test patients, UC QWK", lambda y, p: qwk(y, p, 4)),
             ("gastrovision", "GastroVision shared classes, macro-F1", lambda y, p: macro_f1(y, p, K15)))
    for key, title, metric in tests:
        print(f"\n{title}")
        ref = results[0].get(key)
        for r in results:
            if key not in r:
                print(f"  {r['name']:28s} not available for this model")
                continue
            path, group, y, p = r[key]
            line = f"  {r['name']:28s} {metric(y, p):.4f} (n={len(y)})"
            if ref is not None and r is not results[0]:
                j = aligned(ref[0], path)
                line += "  vs %s %+.4f [%+.4f, %+.4f]" % (results[0]["name"], *paired_bootstrap(
                    metric, ref[2], p[j], ref[3], ref[1]))
            print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--external", action="store_true")
    args = ap.parse_args()
    if args.external:
        return report_external(args.runs)
    results = [collect(r) for r in args.runs]
    f15 = lambda y, p: macro_f1(y, p, K15)
    for r in results:
        print(f"\n== {r['name']} ({len(r['pred'])} images)")
        if r["only"]:
            print(f"trained for {r['only']} only")
        else:
            print(f"15 classes: accuracy {(r['pred'] == r['y15']).mean():.4f}  macro-F1 {f15(r['y15'], r['pred']):.4f}  "
                  f"folds {np.mean(r['f1_folds']):.4f} +- {np.std(r['f1_folds'], ddof=1):.4f}")
        for f, (_, _, y, p, *ranges) in r["grade"].items():
            print(f"{f} grading ({len(y)} exact): QWK {qwk(y, p, len(FINDINGS[f])):.4f}  MAE {grade_mae(y, p):.4f}")
            for s, lo, hi in zip(RANGE_SCORES, ranges[::2], ranges[1::2]):
                print(f"  90% ranges, {s:9s} rule: cover {((lo <= y) & (y <= hi)).mean():.3f}, "
                      f"{(hi - lo + 1).mean():.2f} grades on average")
        for rate, x in r["referral"].items():
            print(f"refer about {rate:.0%}: referred {x['referred']:.1%}, error {x['error_all']:.2%} -> "
                  f"{x['error_kept']:.2%}, errors caught {x['errors_referred']:.0%}")
    ref = results[0]
    for r in results[1:]:
        print(f"\n-- {r['name']} minus {ref['name']} (95% CI, resampling duplicate groups)")
        if not (r["only"] or ref["only"]):
            j = aligned(ref["path"], r["path"])
            print("macro-F1 %+.4f [%+.4f, %+.4f]" % paired_bootstrap(
                f15, ref["y15"], r["pred"][j], ref["pred"], ref["group"]))
        for f in ORDINAL:
            if f in r["grade"] and f in ref["grade"]:
                a, b = r["grade"][f], ref["grade"][f]
                j = aligned(b[0], a[0])
                k = len(FINDINGS[f])
                print(f"{f} QWK %+.4f [%+.4f, %+.4f]" % paired_bootstrap(
                    lambda y, p: qwk(y, p, k), b[2], a[3][j], b[3], b[1]))


if __name__ == "__main__":
    main()
