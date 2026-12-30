"""Metrics, paired cluster bootstrap, referral and grade ranges. NumPy only."""
import numpy as np


def macro_f1(y, p, k):
    cm = np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)
    support = cm.sum(1) > 0
    f1 = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return f1[support].mean()


def qwk(y, p, k):
    """Quadratic weighted kappa: agreement with the true grade, larger mistakes cost more."""
    cm = np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k).astype(float)
    w = (np.arange(k)[:, None] - np.arange(k)[None]) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    denom = (w * expected).sum()
    return 1 - (w * cm).sum() / denom if denom else np.nan


def grade_mae(y, p):
    return np.abs(np.asarray(y) - np.asarray(p)).mean()


def paired_bootstrap(metric, y, pred_a, pred_b, groups, n=2000, seed=0):
    """metric(A) - metric(B) with a 95% CI, resampling whole groups (patients or duplicate groups)."""
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        diffs.append(metric(y[idx], pred_a[idx]) - metric(y[idx], pred_b[idx]))
    lo, hi = np.nanquantile(diffs, [0.025, 0.975])
    return metric(y, pred_a) - metric(y, pred_b), lo, hi


def referral_threshold(confidence, rate):
    """Confidence below which images are referred. Choose it on validation data."""
    return np.quantile(confidence, rate)


def referral_report(correct, confidence, threshold):
    keep = np.asarray(confidence) >= threshold
    correct = np.asarray(correct)
    return {"referred": 1 - keep.mean(),
            "error_kept": 1 - correct[keep].mean() if keep.any() else np.nan,
            "error_all": 1 - correct.mean(),
            "errors_referred": (~correct[~keep]).sum() / max((~correct).sum(), 1)}


def _range_scores(probs):
    """Per grade: probability needed for the growing range around the top grade to reach it."""
    n, k = probs.shape
    scores = np.empty((n, k))
    for i, p in enumerate(probs):
        lo = hi = int(p.argmax())
        total = p[lo]
        scores[i, lo] = total
        while lo > 0 or hi < k - 1:  # grow to the more likely neighbour, so ranges stay contiguous
            left, right = p[lo - 1] if lo > 0 else -1, p[hi + 1] if hi < k - 1 else -1
            if left >= right:
                lo -= 1
                total += left
                scores[i, lo] = total
            else:
                hi += 1
                total += right
                scores[i, hi] = total
    return scores


def _ring_scores(probs):
    """OCP-PLL score (Ju et al. 2027, Eq. 3): probability of all grades at most as far from the top grade."""
    probs = np.asarray(probs)
    k = np.arange(probs.shape[1])
    d = np.abs(k[None] - probs.argmax(1)[:, None])
    return (probs[:, None, :] * (d[:, None, :] <= d[:, :, None])).sum(2)


RANGE_SCORES = {"neighbour": _range_scores, "ocp": _ring_scores}


def calibrate_ranges(probs, grades, alpha=0.1, score="neighbour"):
    """Split-conformal threshold from held-out validation images with exact grades."""
    s = RANGE_SCORES[score](np.asarray(probs))[np.arange(len(grades)), grades]
    rank = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if rank > len(s) else np.sort(s)[rank - 1]


def grade_ranges(probs, threshold, score="neighbour"):
    """(lowest, highest) grade per image. The top grade is always included."""
    probs = np.asarray(probs)
    inside = RANGE_SCORES[score](probs) <= threshold
    inside[np.arange(len(probs)), probs.argmax(1)] = True
    return inside.argmax(1), probs.shape[1] - 1 - inside[:, ::-1].argmax(1)
