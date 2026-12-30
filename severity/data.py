"""Manifest loading, transforms and per-epoch sampling."""
import csv
import hashlib
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from .frames import RandomCorners, clean_frame
from .labels import CLASS15_NAMES, LABEL_SETS, apply_policy, label_mask

N_FOLDS = 5
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def read_manifest(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


COARSE = {"uc-0": "uc-0-1", "uc-1": "uc-0-1", "uc-2": "uc-2-3", "uc-3": "uc-2-3"}


def coarsen(row, share):
    """Blur the exact LIMUC grade of a fixed share of patients to 0-1 / 2-3.

    Simulates a dataset that only records "remission or active disease". The exact grade
    stays known, so ways of using uncertain labels can be compared on many images.
    Whole patients are chosen, by a hash, so the choice is the same in every run.
    """
    if row["source"] != "limuc" or row["label"] not in COARSE:
        return row
    u = int(hashlib.md5(row["group"].encode()).hexdigest()[:8], 16) / 16 ** 8
    return {**row, "label": COARSE[row["label"]]} if u < share else row


def split_rows(rows, fold, sources=("hyperkvasir",), policy="set", limuc_coarse=0.0):
    """Train / validation / test rows for one outer fold.

    Test is HyperKvasir fold `fold`; validation is the next fold. LIMUC contributes the same
    fold for validation and its remaining non-test patients to training. Its fold `fold` is
    simply left out, so every fold trains on the same share of LIMUC as of HyperKvasir.
    GastroVision contributes only its "train" half. The label policy changes training only:
    validation and test always keep the original labels.
    """
    test, val = str(fold), str((fold + 1) % N_FOLDS)
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        if r["source"] not in sources:
            continue
        if r["fold"] == "test":
            continue  # external test images, never touched here
        if r["fold"] == "train":
            part = "train"
        elif r["fold"] == test:
            if r["source"] != "hyperkvasir":
                continue
            part = "test"
        else:
            part = "val" if r["fold"] == val else "train"
        if part == "train":
            r = coarsen(r, limuc_coarse)
            label = apply_policy(r["label"], policy)
            if label is None:
                continue
            r = {**r, "label": label}
        out[part].append(r)
    return out


class PadToSquare:
    """Keeps the aspect ratio: black bars, like the borders endoscopy frames already have."""

    def __call__(self, im):
        w, h = im.size
        s = max(w, h)
        left, top = (s - w) // 2, (s - h) // 2
        return TF.pad(im, [left, top, s - w - left, s - h - top])


def build_transform(size, train, clean=True):
    steps = [T.Lambda(clean_frame)] if clean else []
    if train and clean:
        steps.append(RandomCorners())
    steps += [PadToSquare(), T.Resize((size, size), antialias=True)]
    if train:
        steps += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            # mild colour change only: redness is part of the grading criteria
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        ]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


def only_finding(rows, finding):
    """Rows of one finding, to train a model for a single clinical scale."""
    return [r for r in rows if LABEL_SETS[r["label"]][0][0] == finding]


def external_rows(rows):
    """Reserved outside tests: LIMUC test patients and half of GastroVision."""
    return [r for r in rows if r["fold"] == "test"]


class ManifestDataset(Dataset):
    """Items: image, allowed-leaf mask, 15-class index (-1 if none), source, row index."""

    def __init__(self, rows, root, size, train, clean=True):
        self.rows, self.root, self.transform = rows, root, build_transform(size, train, clean)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(os.path.join(self.root, r["path"])) as im:
            x = self.transform(im.convert("RGB"))
        c = CLASS15_NAMES.index(r["class15"]) if r["class15"] else -1
        return x, label_mask(r["label"]), c, r["source"], i


class MixedSampler(Sampler):
    """Every HyperKvasir image once per epoch, plus a random share of the extra data.

    extra_ratio = extra images per HyperKvasir image. Without a limit LIMUC (over 9,000
    training images) would dominate the shared encoder. Extra images are drawn evenly over
    their labels, because more than half of LIMUC is Mayo 0. Reproducible per (seed, epoch).
    """

    def __init__(self, rows, extra_ratio=0.5, seed=0, n_extra=None):
        """n_extra: exact number of extra images per epoch, instead of extra_ratio."""
        self.main = [i for i, r in enumerate(rows) if r["source"] == "hyperkvasir"]
        self.extra = [i for i, r in enumerate(rows) if r["source"] != "hyperkvasir"]
        labels = [rows[i]["label"] for i in self.extra]
        count = {c: labels.count(c) for c in set(labels)}
        self.p = np.array([1 / count[c] for c in labels])
        self.n_extra = min(int(len(self.main) * extra_ratio) if n_extra is None else n_extra, len(self.extra))
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.main) + self.n_extra

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        idx = list(self.main)
        if self.n_extra:
            idx += rng.choice(self.extra, self.n_extra, replace=False, p=self.p / self.p.sum()).tolist()
        return iter(rng.permutation(idx).tolist())
