"""Metrics for binary classifiers from logits (2 classes)."""
from __future__ import annotations

import numpy as np
from scipy.special import log_softmax, softmax
from scipy.stats import rankdata


def probs(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    return softmax(np.asarray(logits, dtype=np.float64) / T, axis=1)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with mid-ranks for ties."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_many(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """AUROC for each column of S (n, m) with shared labels y."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    R = np.apply_along_axis(rankdata, 0, S)
    return (R[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece_top_label(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-mass bins."""
    conf = p.max(1)
    pred = p.argmax(1)
    correct = (pred == y).astype(float)
    order = np.argsort(conf)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(y) * abs(correct[b].mean() - conf[b].mean()) for b in bins if len(b)))


def ece_positive(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Calibration of P(positive) with equal-mass bins."""
    q = p[:, 1]
    order = np.argsort(q)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(y) * abs(y[b].mean() - q[b].mean()) for b in bins if len(b)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p[:, 1] - y) ** 2))


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    lp = log_softmax(np.asarray(logits, dtype=np.float64) / T, axis=1)
    return float(-lp[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def aurc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the risk-coverage curve, maximum softmax probability as confidence (lower = better)."""
    conf = p.max(1)
    err = (p.argmax(1) != y).astype(float)
    order = np.argsort(-conf, kind="mergesort")
    risks = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    return float(risks.mean())


def threshold_for_sensitivity(p_pos: np.ndarray, y: np.ndarray, target: float) -> float:
    """Largest threshold whose sensitivity on (p_pos, y) is at least `target`."""
    pos = np.sort(p_pos[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(k, 0)])


def sens_spec(p_pos: np.ndarray, y: np.ndarray, thr: float) -> tuple[float, float]:
    pred = p_pos >= thr
    sens = pred[y == 1].mean() if (y == 1).any() else np.nan
    spec = (~pred[y == 0]).mean() if (y == 0).any() else np.nan
    return float(sens), float(spec)


def all_metrics(logits: np.ndarray, y: np.ndarray, n_bins: int = 15, T: float = 1.0, thr: float | None = None) -> dict:
    p = probs(logits, T)
    out = {
        "auroc": auroc(y, p[:, 1]),
        "ece": ece_top_label(p, y, n_bins),
        "ece_pos": ece_positive(p, y, n_bins),
        "brier": brier(p, y),
        "nll": nll(logits, y, T),
        "aurc": aurc(p, y),
        "accuracy": float((p.argmax(1) == y).mean()),
        "prevalence": float(y.mean()),
        "n": int(len(y)),
    }
    if thr is not None:
        out["sens_at_thr"], out["spec_at_thr"] = sens_spec(p[:, 1], y, thr)
    return out


def cluster_bootstrap_indices(groups: np.ndarray, B: int, seed: int) -> list[np.ndarray]:
    """Row indices for B cluster-bootstrap replicates (clusters resampled with replacement)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[k] for k in pick]))
    return out
