"""Grouped, stratified splitting (no group appears in two splits)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def grouped_split(df: pd.DataFrame, group_col: str, label_col: str, fractions: dict, seed: int) -> pd.Series:
    """Assign each row to train/val/test so that groups never cross splits and the
    label prevalence is similar in each split. Groups are labelled by their
    majority label; assignment is greedy on shuffled groups within label strata."""
    rng = np.random.default_rng(seed)
    g = df.groupby(group_col)[label_col].agg(lambda s: int(round(s.mean()))).rename("glabel").reset_index()
    sizes = df.groupby(group_col).size().rename("n").reset_index()
    g = g.merge(sizes, on=group_col)
    names = list(fractions)
    target = np.array([fractions[k] for k in names], dtype=float)
    assign = {}
    for lab, sub in g.groupby("glabel"):
        sub = sub.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        total = sub["n"].sum()
        filled = np.zeros(len(names))
        for _, row in sub.iterrows():
            deficit = target * total - filled
            k = int(np.argmax(deficit))
            assign[row[group_col]] = names[k]
            filled[k] += row["n"]
    return df[group_col].map(assign)


def stratified_subset(labels: np.ndarray, n: int, seed: int, groups: np.ndarray | None = None) -> np.ndarray:
    """Fixed subset of size n, stratified by label, at most one item per group when groups are given."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(labels))
    if groups is not None:
        order = rng.permutation(len(idx))
        _, first = np.unique(groups[order], return_index=True)
        idx = np.sort(order[first])
    out = []
    labs = labels[idx]
    for lab in np.unique(labs):
        pool = idx[labs == lab]
        k = int(round(n * len(pool) / len(idx)))
        out.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    sel = np.sort(np.concatenate(out))
    return sel[:n] if len(sel) > n else sel
