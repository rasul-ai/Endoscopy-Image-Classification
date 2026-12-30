"""
Label space for severity-aware classification.

Every image is described by the set of *leaves* its label allows. A leaf is a finding
plus, where a clinical scale exists, one grade on it. Exact, in-between and ungraded
labels then share one format:

    LIMUC Mayo 2            -> {uc/mayo-2}
    HyperKvasir UC 1-2      -> {uc/mayo-1, uc/mayo-2}
    GastroVision esophagitis-> {egj/la-a, egj/la-b-d}
"""
import torch

# finding -> its grades, in clinical order where the finding is in ORDINAL
FINDINGS = {
    "uc": ["mayo-0", "mayo-1", "mayo-2", "mayo-3"],
    "egj": ["z-line", "la-a", "la-b-d"],
    "dyed": ["lifted-polyps", "resection-margins"],
    "bowel-prep": ["bbps-0-1", "bbps-2-3", "impacted-stool"],
    "cecum": ["cecum"],
    "polyps": ["polyps"],
    "pylorus": ["pylorus"],
    "retroflex-rectum": ["retroflex-rectum"],
    "retroflex-stomach": ["retroflex-stomach"],
}
ORDINAL = ("uc", "egj")

FINDING_NAMES = list(FINDINGS)
LEAVES = [(f, g) for f, grades in FINDINGS.items() for g in grades]
LEAF_INDEX = {leaf: i for i, leaf in enumerate(LEAVES)}
FINDING_SLICE = {}
for _f in FINDING_NAMES:
    _i = [i for i, (f, _) in enumerate(LEAVES) if f == _f]
    FINDING_SLICE[_f] = slice(_i[0], _i[-1] + 1)

# The 15 classes of the original task (alphabetical) -> leaves they contain
CLASS15 = {
    "bbps-0-1": [("bowel-prep", "bbps-0-1")],
    "bbps-2-3": [("bowel-prep", "bbps-2-3")],
    "cecum": [("cecum", "cecum")],
    "dyed-lifted-polyps": [("dyed", "lifted-polyps")],
    "dyed-resection-margins": [("dyed", "resection-margins")],
    "esophagitis-a": [("egj", "la-a")],
    "esophagitis-b-d": [("egj", "la-b-d")],
    "impacted-stool": [("bowel-prep", "impacted-stool")],
    "polyps": [("polyps", "polyps")],
    "pylorus": [("pylorus", "pylorus")],
    "retroflex-rectum": [("retroflex-rectum", "retroflex-rectum")],
    "retroflex-stomach": [("retroflex-stomach", "retroflex-stomach")],
    "ulcerative-colitis-mild": [("uc", "mayo-0"), ("uc", "mayo-1")],
    "ulcerative-colitis-severe": [("uc", "mayo-2"), ("uc", "mayo-3")],
    "z-line": [("egj", "z-line")],
}
CLASS15_NAMES = list(CLASS15)

# Source label -> allowed leaves
LABEL_SETS = {c: leaves for c, leaves in CLASS15.items() if not c.startswith("ulcerative")}
LABEL_SETS.update({f"uc-{lo}" if lo == hi else f"uc-{lo}-{hi}": [("uc", f"mayo-{g}") for g in range(lo, hi + 1)]
                   for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (2, 3))})
LABEL_SETS["esophagitis-ungraded"] = [("egj", "la-a"), ("egj", "la-b-d")]


def is_exact(label):
    return len(LABEL_SETS[label]) == 1


def apply_policy(label, policy):
    """How to train on a label that allows more than one grade.

    set    keep every allowed grade (proposed)
    drop   leave the image out: returns None
    force  one class, as in the original 15-class task: 0-1 -> 1, 1-2 -> 2, 2-3 -> 3;
           an ungraded esophagitis has no defensible single grade and is left out
    """
    if policy not in ("set", "drop", "force"):
        raise ValueError(f"unknown policy {policy!r}")
    if policy == "set" or is_exact(label):
        return label
    if policy == "drop" or label == "esophagitis-ungraded":
        return None
    return f"uc-{label[-1]}"


def label_mask(label):
    """Boolean vector over LEAVES: True for each allowed leaf."""
    mask = torch.zeros(len(LEAVES), dtype=torch.bool)
    mask[[LEAF_INDEX[leaf] for leaf in LABEL_SETS[label]]] = True
    return mask


# (15, n_leaves): sums leaf probabilities into the original 15 classes
CLASS15_MATRIX = torch.zeros(len(CLASS15), len(LEAVES))
for _r, _leaves in enumerate(CLASS15.values()):
    CLASS15_MATRIX[_r, [LEAF_INDEX[leaf] for leaf in _leaves]] = 1.0
