"""
Compare endoscopist answers with the dataset labels.

    python scripts/severity/score_review.py runs/severity/review/key.csv answers_AB.csv [answers_CD.csv ...]

Reports, for each reviewer and kind of image: agreement with the dataset label, how often a second
answer was also reasonable, how often no grade was possible, and the reviewer's own consistency on
repeated images. With several reviewers it also reports their agreement with each other.
"""
import argparse
import csv
import itertools
import os
import sys

from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from severity.labels import LABEL_SETS

SCALES = {"uc": ["mayo-0", "mayo-1", "mayo-2", "mayo-3"], "egj": ["z-line", "la-a", "la-b-d"]}
NO_GRADE = ("other", "cannot-tell")


def coarse(answer):
    """The dataset joins LA grades B, C and D."""
    return "la-b-d" if answer in ("la-b", "la-c", "la-d") else answer


def judge(key, answer):
    allowed = {g for _, g in LABEL_SETS[key["label"]]}
    best, also = coarse(answer["best"]), {coarse(a) for a in answer["also"].split(";") if a}
    graded = best not in NO_GRADE and answer["quality"] != "poor"
    if best == "both":  # a lifted polyp and a margin in one image: either dataset label is right
        also |= {"lifted-polyps", "resection-margins"}
    return {"graded": graded, "agree": graded and best in allowed,
            "reasonable": graded and bool(({best} | also) & allowed),
            "several": graded and len(({best} | also) - {"both"}) > 1}


def interval(k, n, z=1.96):
    """Wilson 95% interval."""
    if not n:
        return "-"
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return f"{k}/{n} = {100 * p:.0f}% ({100 * max(0, mid - half):.0f}-{100 * min(1, mid + half):.0f})"


def read_answers(path, key):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or any(r["id"] not in key or r["set"] != key[r["id"]]["set"] for r in rows):
        raise SystemExit(f"{path}: these answers do not belong to this key")
    return rows[0]["reviewer"], {r["id"]: r for r in rows if r["best"] and r["quality"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key")
    ap.add_argument("answers", nargs="+")
    args = ap.parse_args()
    with open(args.key, newline="") as fh:
        key = {r["id"]: r for r in csv.DictReader(fh)}
    first = [k for k in key.values() if not k["repeat_of"]]
    reviewers = [read_answers(p, key) for p in args.answers]

    for name, ans in reviewers:
        print(f"\nReviewer {name}: {len(ans)} of {len(key)} answered")
        for family in ("uc", "egj", "dyed"):
            for reason in ("hard", "clear", "conflict", "in-between"):
                j = [judge(k, ans[k["id"]]) for k in first
                     if k["family"] == family and k["reason"] == reason and k["id"] in ans]
                if not j:
                    continue
                n = sum(x["graded"] for x in j)
                print(f"  {family:5s}{reason:11s} no grade possible {len(j) - n}/{len(j)}; of graded: "
                      f"best answer = dataset {interval(sum(x['agree'] for x in j), n)}; "
                      f"dataset label reasonable {interval(sum(x['reasonable'] for x in j), n)}; "
                      f"several reasonable {interval(sum(x['several'] for x in j), n)}")
        pairs = [(ans[k["repeat_of"]], ans[k["id"]]) for k in key.values()
                 if k["repeat_of"] and k["id"] in ans and k["repeat_of"] in ans]
        print(f"  same answer on repeated images {interval(sum(a['best'] == b['best'] for a, b in pairs), len(pairs))}")

    for (n1, a1), (n2, a2) in itertools.combinations(reviewers, 2):
        print(f"\n{n1} and {n2}")
        for family in ("uc", "egj", "dyed"):
            ids = [k["id"] for k in first if k["family"] == family and k["id"] in a1 and k["id"] in a2]
            x, y = [coarse(a1[i]["best"]) for i in ids], [coarse(a2[i]["best"]) for i in ids]
            line = f"  {family:5s}same best answer {interval(sum(a == b for a, b in zip(x, y)), len(ids))}"
            if family in SCALES:
                s = SCALES[family]
                both = [(s.index(a), s.index(b)) for a, b in zip(x, y) if a in s and b in s]
                if len(set(both)) > 1:
                    q = cohen_kappa_score(*zip(*both), weights="quadratic", labels=range(len(s)))
                    line += f"; QWK {q:.2f} on {len(both)} images both graded"
            print(line)
    print("\nHard images were chosen by model errors: do not quote their disagreement as the dataset's error rate.")


if __name__ == "__main__":
    main()
