"""Prepare Camelyon17-WILDS patches (96x96).

Source hospitals: WILDS centers 0, 3, 4. External hospitals: centers 1 and 2.
ID test = patient-disjoint (1 patient per source hospital). Validation = slide-disjoint
from training slides (patients shared; used only for early stopping, temperature scaling
and the operating threshold). External samples are drawn label-blind, stratified by slide.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..utils import code_tree_hash, env_info, load_study, sha256_file, write_json
from .imageops import open_array
from .seal import seal_labels
from .splits import stratified_subset

META_COLS = ["label", "center", "patient", "node", "x_coord", "y_coord", "slide"]


def read_metadata(parquets: list[Path]) -> pd.DataFrame:
    import pyarrow.parquet as pq
    parts = []
    for f in parquets:
        pf = pq.ParquetFile(f)
        t = pf.read(columns=META_COLS).to_pandas()
        t["file"] = str(f)
        t["row"] = np.arange(len(t))
        parts.append(t)
    m = pd.concat(parts, ignore_index=True)
    m["uid"] = ("c" + m["center"].astype(str) + "_s" + m["slide"].astype(str) + "_x" + m["x_coord"].astype(str)
                + "_y" + m["y_coord"].astype(str))
    return m


def plan_samples(meta: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg["sample_seed"])
    src = meta[meta["center"].isin(cfg["source_centers"])].copy()
    # patient-disjoint ID test: whole patients, drawn at random per hospital until at least
    # `id_test_fraction` of that hospital's patches (and both classes) are covered
    test_pat = []
    for c, sub in src.groupby("center"):
        counts = sub.groupby("patient").size()
        pats = list(rng.permutation(np.sort(counts.index.to_numpy())))
        chosen, n = [], 0
        while pats and (n < cfg["id_test_fraction"] * len(sub)
                        or sub[sub["patient"].isin(chosen)]["label"].nunique() < 2):
            p = pats.pop(0); chosen.append(p); n += counts[p]
        if not pats:
            raise RuntimeError(f"centre {c}: cannot form a patient-disjoint test set and keep training patients")
        test_pat += chosen
    is_test = src["patient"].isin(test_pat)
    rest = src[~is_test]
    # slide-disjoint validation: ~15% of remaining slides per centre
    val_slides = []
    for c, sub in rest.groupby("center"):
        slides = np.sort(sub["slide"].unique())
        k = max(1, int(round(0.15 * len(slides))))
        val_slides += list(rng.choice(slides, size=k, replace=False))
    is_val = rest["slide"].isin(val_slides)

    def take(df, n, seed):
        idx = stratified_subset(df["label"].to_numpy(), min(n, len(df)), seed)
        return df.iloc[idx]

    plan = {
        "train": take(rest[~is_val], cfg["n_train"], cfg["sample_seed"] + 1).assign(split="train"),
        "val": take(rest[is_val], cfg["n_val"], cfg["sample_seed"] + 2).assign(split="val"),
        "test": take(src[is_test], cfg["n_id_test"], cfg["sample_seed"] + 3).assign(split="test"),
    }
    for c in cfg["external_centers"]:
        sub = meta[meta["center"] == c]
        # label-blind: stratify by slide only
        per = sub.groupby("slide").size()
        alloc = np.floor(per / per.sum() * cfg["n_external_per_center"]).astype(int)
        rows = []
        for s, k in alloc.items():
            pool = sub[sub["slide"] == s]
            rows.append(pool.iloc[rng.choice(len(pool), size=min(k, len(pool)), replace=False)])
        plan[f"ext_center{c}"] = pd.concat(rows)
    return plan


def extract_images(plan_df: pd.DataFrame, out_arr: np.memmap) -> None:
    import pyarrow.parquet as pq
    pos = {}
    for i, (f, r) in enumerate(zip(plan_df["file"], plan_df["row"])):
        pos.setdefault(f, {})[int(r)] = i
    for f, rows in pos.items():
        pf = pq.ParquetFile(f)
        offset = 0
        for batch in pf.iter_batches(columns=["image"], batch_size=4096):
            col = batch.column(0).to_pylist()
            for j, item in enumerate(col):
                k = offset + j
                if k in rows:
                    b = item["bytes"] if isinstance(item, dict) else item
                    out_arr[rows[k]] = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)
            offset += len(col)
    out_arr.flush()


def prepare(out: Path, parquets: list[Path], public_key_pem: bytes, study: dict) -> dict:
    cfg = study["data"]["histo"]
    size = study["training"]["histo"]["store_size"]
    out = Path(out)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    meta = read_metadata(parquets)
    report = {"modality": "histo", "env": env_info(), "code": code_tree_hash()["__tree__"], "n_rows_total": int(len(meta)),
              "rows_per_center": meta.groupby("center").size().to_dict()}
    plan = plan_samples(meta, cfg)

    # source arrays (train, val, test concatenated)
    src = pd.concat([plan["train"], plan["val"], plan["test"]], ignore_index=True)
    arr = open_array(out / "arrays/source.u8.npy", len(src), size)
    extract_images(src, arr)
    src.insert(0, "idx", np.arange(len(src)))
    src = src.rename(columns={"patient": "patient_id", "slide": "slide_id"})
    src["image_id"] = src["uid"]
    src["group_id"] = src["patient_id"]
    src["site"] = "center" + src["center"].astype(str)
    src[["idx", "image_id", "group_id", "patient_id", "slide_id", "site", "label", "split"]].to_csv(out / "manifests/source.csv", index=False)
    report["source_counts"] = src.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()
    # hospital- and patient-level separation (over the whole mirror, before sampling)
    pc = meta.groupby("patient")["center"].nunique()
    sc = meta.groupby("slide")["center"].nunique()
    ext_pat = set(meta.loc[meta["center"].isin(cfg["external_centers"]), "patient"])
    report["separation"] = {"patients_in_more_than_one_hospital": int((pc > 1).sum()),
                            "slides_in_more_than_one_hospital": int((sc > 1).sum()),
                            "source_patients_also_in_external_hospitals": int(len(set(src["patient_id"]) & ext_pat)),
                            "slides_per_patient_max": int(meta.groupby("patient")["slide"].nunique().max())}
    assert report["separation"]["patients_in_more_than_one_hospital"] == 0, "a patient appears in two hospitals"
    assert report["separation"]["source_patients_also_in_external_hospitals"] == 0, "source patient in an external hospital"
    report["id_test_patients"] = sorted(map(int, src.loc[src["split"] == "test", "patient_id"].unique()))
    report["patients_per_center"] = {int(c): int(n) for c, n in meta[meta["center"].isin(cfg["source_centers"])].groupby("center")["patient"].nunique().items()}
    report["slides_per_split"] = src.groupby("split")["slide_id"].nunique().to_dict()
    assert not set(src.loc[src.split == "test", "patient_id"]) & set(src.loc[src.split != "test", "patient_id"]), "patient leakage"
    assert not set(src.loc[src.split == "val", "slide_id"]) & set(src.loc[src.split == "train", "slide_id"]), "slide leakage"

    test = src[src["split"] == "test"]
    (out / "subsets").mkdir(exist_ok=True)
    np.save(out / "subsets/xai.npy", test["idx"].to_numpy()[stratified_subset(test["label"].to_numpy(), study["proxies"]["n_xai"], cfg["sample_seed"] + 4)])
    np.save(out / "subsets/corruption.npy", test["idx"].to_numpy()[stratified_subset(test["label"].to_numpy(), study["proxies"]["n_corruption"], cfg["sample_seed"] + 5)])

    report["externals"] = {}
    for c in cfg["external_centers"]:
        site = f"center{c}"
        df = plan[f"ext_center{c}"].reset_index(drop=True)
        earr = open_array(out / f"arrays/ext_{site}.u8.npy", len(df), size)
        extract_images(df, earr)
        labels = pd.DataFrame({"image_id": df["uid"], "label": df["label"].astype(int)})
        pub = pd.DataFrame({"idx": np.arange(len(df)), "image_id": df["uid"], "patient_id": df["patient"],
                            "slide_id": df["slide"], "keep": True})
        pub.to_csv(out / f"manifests/ext_{site}.csv", index=False)
        (out / "sealed").mkdir(exist_ok=True)
        rec = seal_labels(labels, "image_id", site, public_key_pem, out / f"sealed/ext_{site}.sealed.json")
        report["externals"][site] = {"n_images": len(df), "array_sha256": sha256_file(out / f"arrays/ext_{site}.u8.npy"), "seal": rec}
        del labels, df
    report["source_array_sha256"] = sha256_file(out / "arrays/source.u8.npy")
    write_json(report, out / "prep_report.json")
    return report


def main(argv=None):
    from .download import download_camelyon_parquets
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--public-key", required=True)
    args = ap.parse_args(argv)
    study = load_study()
    cfg = study["data"]["histo"]
    files = download_camelyon_parquets(Path(args.raw), cfg["hf_repo"], cfg["hf_revision"])
    # verify the mirror reproduces the official WILDS split sizes
    import pyarrow.parquet as pq
    counts = {"train": 0, "validation": 0, "test": 0}
    for f in files:
        for k in counts:
            if f"/{k}-" in str(f).replace("\\", "/"):
                counts[k] += pq.ParquetFile(f).metadata.num_rows
    if counts != cfg["expected_counts"]:
        raise RuntimeError(f"mirror split sizes {counts} differ from expected {cfg['expected_counts']}")
    report = prepare(Path(args.out), files, Path(args.public_key).read_bytes(), study)
    report["mirror_counts"] = counts
    write_json(report, Path(args.out) / "prep_report.json")
    print("done:", report["source_counts"], {k: v["n_images"] for k, v in report["externals"].items()})


if __name__ == "__main__":
    main()
