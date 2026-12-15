"""Output checks run inside the notebooks.

  python -m tpv.check data  <data_dir>             prepared data: schema, counts, no external labels
  python -m tpv.check runs  <runs_dir> [--design design.json --modality derm]   completeness and failures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import design_runs, is_valid_done, load_study, read_json

import re
LABEL_COL = re.compile(r"(^|_)(label|labels|y|target|diagnos\w*|dx|malignant|benign|melanocytic|biopsed|tumou?r)(_|$)", re.I)
RUN_FILES = ["result.json", "train_log.csv", "preds_val.npz", "preds_test.npz", "corruption.json",
             "xai_per_image.npz", "xai_multiverse.json", "DONE"]


def check_data(d: Path) -> dict:
    rep = read_json(d / "prep_report.json")
    problems = []
    src = pd.read_csv(d / "manifests/source.csv")
    arr = np.load(d / "arrays/source.u8.npy", mmap_mode="r")
    if len(arr) != len(src):
        problems.append("source array and manifest lengths differ")
    for split in ("train", "val", "test"):
        y = src.loc[src["split"] == split, "label"]
        if y.nunique() < 2:
            problems.append(f"source {split} split lacks a class")
    gcol = "group_id"
    sets = {s: set(src.loc[src["split"] == s, gcol]) for s in ("train", "val", "test")}
    if sets["test"] & (sets["train"] | sets["val"]):
        problems.append("a lesion group / patient of the ID test set also appears in train or validation")
    if rep.get("modality") == "derm" and sets["train"] & sets["val"]:
        problems.append("a lesion group crosses train and validation")
    for f in sorted((d / "manifests").glob("ext_*.csv")):
        e = pd.read_csv(f)
        bad = [c for c in e.columns if LABEL_COL.search(c)]
        if bad:
            problems.append(f"{f.name} has label-like columns {bad}")
        site = f.stem[4:]
        sealed = d / f"sealed/ext_{site}.sealed.json"
        if not sealed.exists():
            problems.append(f"no sealed labels for {site}")
        else:
            rec = read_json(sealed)
            if "token_b64" not in rec or rec.get("n_rows", 0) < len(e):
                problems.append(f"sealed record of {site} incomplete")
        ea = np.load(d / f"arrays/ext_{site}.u8.npy", mmap_mode="r")
        if len(ea) != len(e):
            problems.append(f"{site}: array and manifest lengths differ")
    for txt in d.rglob("*.json"):
        if "sealed" in txt.parts:
            continue
        t = txt.read_text()
        for w in ('"Malignant"', '"Benign"', '"Indeterminate"', '"Melanoma, NOS"'):
            if w in t:
                problems.append(f"{txt.name} contains {w}")
    out = {"modality": rep.get("modality"), "n_source": len(src),
           "source_counts": src.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
           "externals": {k: v["n_images"] for k, v in rep.get("externals", {}).items()},
           "problems": problems, "ok": not problems}
    return out


def check_runs(dirs: list[Path], design: dict | None, modality: str) -> dict:
    wanted = design_runs(load_study(), modality, design)
    done, failed, incomplete = [], {}, []
    for rid in wanted:
        hits = [x / rid for x in dirs if is_valid_done(x / rid)]
        if hits:
            r = hits[0]
            miss = [f for f in RUN_FILES if not (r / f).exists()]
            ext = list(r.glob("preds_ext_*.npz"))
            if miss or not ext:
                incomplete.append((rid, miss))
            else:
                done.append(rid)
        else:
            errs = [p for x in dirs for p in (x / rid).glob("ERROR*")] if dirs else []
            if errs:
                failed[rid] = errs[-1].read_text().strip().splitlines()[-1][:200]
    return {"wanted": len(wanted), "done": len(done), "failed": failed, "incomplete": incomplete,
            "remaining": [r for r in wanted if r not in done and r not in failed]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "runs"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--design", default=None)
    ap.add_argument("--modality", default=None)
    a = ap.parse_args(argv)
    if a.what == "data":
        res = check_data(Path(a.paths[0]))
    else:
        res = check_runs([Path(p) for p in a.paths], read_json(a.design) if a.design else None, a.modality)
        res["remaining_n"] = len(res.pop("remaining"))
    print(json.dumps(res, indent=1, default=str))
    if a.what == "data" and not res["ok"]:
        raise SystemExit("DATA CHECK FAILED")


if __name__ == "__main__":
    main()
