"""Prepare dermoscopy data: HAM10000 (source), BCN20000 and PAD-UFES-20 (external).

Output layout (data_derm/):
  arrays/source.u8.npy           (N,256,256,3) HAM10000 images used in the primary task
  arrays/source_masks.u8.npy     (N,256,256)   HAM10000 lesion masks (Tschandl 2020)
  arrays/ext_bcn20000.u8.npy, arrays/ext_padufes20.u8.npy
  manifests/source.csv           idx, image_id, lesion_id, site, label, label_secondary, split
  manifests/ext_<site>.csv       idx, image_id, lesion_id, patient_id, dedup_min_hamming, keep   (NO labels)
  sealed/ext_<site>.sealed.json  encrypted label tables
  subsets/xai.npy, subsets/corruption.npy   indices into the source test split
  prep_report.json
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import env_info, load_label_mapping, load_study, sha256_file, write_json, code_tree_hash
from .imageops import confirm_duplicate, load_mask, load_rgb, min_hamming, open_array, phash_array
from .seal import seal_labels
from .splits import grouped_split, stratified_subset


def map_ham_labels(meta: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    prim = mapping["derm"]["primary"]["ham10000"]
    sec = mapping["derm"]["secondary_mel_vs_nev"]["ham10000"]
    m = meta.copy()
    m["label"] = np.where(m["dx"].isin(prim["positive"]), 1, np.where(m["dx"].isin(prim["negative"]), 0, -1))
    m["label_secondary"] = np.where(m["dx"].isin(sec["positive"]), 1, np.where(m["dx"].isin(sec["negative"]), 0, -1))
    return m[m["label"] >= 0].reset_index(drop=True)


def ham_site(dataset_value) -> str:
    if isinstance(dataset_value, str) and dataset_value.lower().startswith("rosendahl"):
        return "queensland"
    if isinstance(dataset_value, str):
        return "vienna"
    return "unknown"


def _union_groups(groups: np.ndarray, dup_pairs: list[tuple[int, int]]) -> np.ndarray:
    parent = {g: g for g in np.unique(groups)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in dup_pairs:
        a, b = find(groups[i]), find(groups[j])
        if a != b:
            parent[b] = a
    return np.array([find(g) for g in groups])


def prepare_from_tables(out: Path, ham_meta: pd.DataFrame, ham_img: dict, ham_mask: dict,
                        externals: dict, public_key_pem: bytes, study: dict, mapping: dict,
                        provenance: dict | None = None) -> dict:
    """externals: {site: {"public": DataFrame(image_id, lesion_id, patient_id), "labels": DataFrame(image_id, ...),
                          "paths": {image_id: path}}}"""
    cfg = study["data"]["derm"]
    size = study["training"]["derm"]["store_size"]
    out = Path(out)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    report = {"modality": "derm", "provenance": provenance or {}, "env": env_info(), "code": code_tree_hash()["__tree__"]}

    # ---- source
    src = map_ham_labels(ham_meta, mapping)
    src["site"] = src["dataset"].map(ham_site) if "dataset" in src else "unknown"
    n = len(src)
    arr = open_array(out / "arrays/source.u8.npy", n, size)
    marr = open_array(out / "arrays/source_masks.u8.npy", n, size, channels=1)
    for i, iid in enumerate(src["image_id"]):
        arr[i] = load_rgb(ham_img[iid], size)
        marr[i] = load_mask(ham_mask[iid], size) if iid in ham_mask else 0
        if (i + 1) % 2000 == 0:
            print(f"  HAM stored {i + 1}/{n}")
    arr.flush(); marr.flush()
    src["has_mask"] = [iid in ham_mask for iid in src["image_id"]]

    # within-source near-duplicates across lesion groups -> merge groups before splitting
    h_src = phash_array(arr)
    thr = cfg["dedup_hamming_threshold"]
    min_corr = cfg.get("dedup_confirm_min_corr", 0.95)
    pairs = []
    # explicit pairwise distances within the source (self-pairs and same-lesion pairs ignored)
    from .imageops import _popcount64
    for i in range(0, n, 1024):
        q = h_src[i:i + 1024, None]
        D = _popcount64(np.bitwise_xor(q, h_src[None, :]))
        ii, jj = np.where(D <= thr)
        for a, b in zip(ii + i, jj):
            if a < b and src.at[a, "lesion_id"] != src.at[b, "lesion_id"] and confirm_duplicate(arr[a], arr[b], min_corr):
                pairs.append((int(a), int(b)))
    src["group_id"] = _union_groups(src["lesion_id"].to_numpy(), pairs)
    report["source_cross_lesion_near_duplicates"] = len(pairs)
    report["largest_merged_group"] = int(pd.Series(src["group_id"]).value_counts().max())
    if report["largest_merged_group"] > cfg.get("dedup_max_group_warning", 10):
        report["dedup_warning"] = ("a merged lesion group is unusually large: inspect the near-duplicate pairs "
                                   "(manifests/source_near_duplicate_pairs.csv) before continuing")
        print("WARNING:", report["dedup_warning"])
    pd.DataFrame(pairs, columns=["idx_a", "idx_b"]).assign(
        image_a=lambda d: src["image_id"].to_numpy()[d["idx_a"]], image_b=lambda d: src["image_id"].to_numpy()[d["idx_b"]]
    ).to_csv(out / "manifests/source_near_duplicate_pairs.csv", index=False)

    src["split"] = grouped_split(src, "group_id", "label", cfg["split_fractions"], cfg["split_seed"])
    src.insert(0, "idx", np.arange(n))
    keep_cols = ["idx", "image_id", "lesion_id", "group_id", "site", "dx", "label", "label_secondary", "split", "has_mask", "age", "sex", "localization"]
    src[[c for c in keep_cols if c in src]].to_csv(out / "manifests/source.csv", index=False)
    report["source_counts"] = src.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()
    # identifier and leakage report (HAM10000 has lesion_id but no patient identifier)
    ipl = src.groupby("lesion_id").size()
    report["source_identifiers"] = {
        "n_images": int(n), "n_lesions": int(src["lesion_id"].nunique()), "n_groups_after_dedup": int(src["group_id"].nunique()),
        "lesions_with_several_images": int((ipl > 1).sum()), "max_images_per_lesion": int(ipl.max()),
        "groups_in_more_than_one_split": int((src.groupby("group_id")["split"].nunique() > 1).sum()),
        "patient_identifier": "not available in HAM10000: two lesions of one patient can fall in different splits",
        "missing_values": {c: int(src[c].isna().sum()) for c in ("age", "sex", "localization") if c in src}}
    assert report["source_identifiers"]["groups_in_more_than_one_split"] == 0, "lesion-group leakage across splits"

    # fixed evaluation subsets from the test split (labels of the SOURCE are allowed)
    test = src[src["split"] == "test"]
    xai_pool = test[test["has_mask"]]
    xai = stratified_subset(xai_pool["label"].to_numpy(), study["proxies"]["n_xai"], cfg["split_seed"] + 1,
                            groups=xai_pool["group_id"].to_numpy())
    cor = stratified_subset(test["label"].to_numpy(), study["proxies"]["n_corruption"], cfg["split_seed"] + 2,
                            groups=test["group_id"].to_numpy())
    (out / "subsets").mkdir(exist_ok=True)
    np.save(out / "subsets/xai.npy", xai_pool["idx"].to_numpy()[xai])
    np.save(out / "subsets/corruption.npy", test["idx"].to_numpy()[cor])

    # ---- externals (label-blind processing)
    report["externals"] = {}
    for site, ext in externals.items():
        pub = ext["public"].reset_index(drop=True).copy()
        m = len(pub)
        earr = open_array(out / f"arrays/ext_{site}.u8.npy", m, size)
        for i, iid in enumerate(pub["image_id"]):
            earr[i] = load_rgb(ext["paths"][iid], size)
            if (i + 1) % 2000 == 0:
                print(f"  {site} stored {i + 1}/{m}")
        earr.flush()
        h = phash_array(earr)
        dmin, arg = min_hamming(h, h_src)
        dup = np.array([d <= thr and confirm_duplicate(earr[i], arr[arg[i]], min_corr) for i, d in enumerate(dmin)])
        pub.insert(0, "idx", np.arange(m))
        pub["dedup_min_hamming"] = dmin
        pub["dedup_nearest_source"] = src["image_id"].to_numpy()[arg]
        pub["keep"] = ~dup
        cols = [c for c in ["idx", "image_id", "lesion_id", "patient_id", "dedup_min_hamming", "dedup_nearest_source", "keep"] if c in pub]
        pub[cols].to_csv(out / f"manifests/ext_{site}.csv", index=False)
        (out / "sealed").mkdir(exist_ok=True)
        rec = seal_labels(ext["labels"], "image_id", site, public_key_pem, out / f"sealed/ext_{site}.sealed.json")
        report["externals"][site] = {"n_images": m, "n_removed_near_duplicate": int((~pub["keep"]).sum()),
                                     "array_sha256": sha256_file(out / f"arrays/ext_{site}.u8.npy"), "seal": rec}

    report["source_array_sha256"] = sha256_file(out / "arrays/source.u8.npy")
    write_json(report, out / "prep_report.json")
    return report


# ----------------------------------------------------------------------------- Kaggle entry point

def load_pad_tables(pad_dir: Path, min_images: int = 2000):
    """PAD-UFES-20 metadata -> (public table, label table, image paths, checks). Images are matched to
    metadata rows by file stem, so img_id values with or without '.png' both work; stops if < 2,000 match."""
    pm = pd.read_csv(pad_dir / "metadata.csv")
    need = {"img_id", "patient_id", "lesion_id", "diagnostic", "biopsed"}
    if not need <= set(pm.columns):
        raise RuntimeError(f"PAD-UFES-20 metadata lacks columns {need - set(pm.columns)}")
    by_stem = {p.stem: p for p in (pad_dir / "imgs").rglob("*.png")}
    pm["img_stem"] = pm["img_id"].astype(str).str.replace(r"\.png$", "", regex=True)
    missing = int((~pm["img_stem"].isin(by_stem)).sum())
    prov_missing = {"pad_metadata_rows_without_image": missing}
    pm = pm[pm["img_stem"].isin(by_stem)].reset_index(drop=True)
    pm["img_id"] = pm["img_stem"]
    pad_paths = {k: by_stem[k] for k in pm["img_id"]}
    # identifier checks: images per lesion / patient, lesion ids shared by several patients
    lp = pm.groupby("lesion_id")["patient_id"].nunique()
    prov_missing["pad_identifiers"] = {
        "n_images": int(len(pm)), "n_patients": int(pm["patient_id"].nunique()), "n_lesion_ids": int(pm["lesion_id"].nunique()),
        "n_patient_lesion_pairs": int(pm[["patient_id", "lesion_id"]].drop_duplicates().shape[0]),
        "lesion_ids_used_by_several_patients": int((lp > 1).sum()),
        "max_images_per_patient": int(pm.groupby("patient_id").size().max()),
        "img_id_had_png_extension": bool(pd.read_csv(pad_dir / "metadata.csv", usecols=["img_id"])["img_id"].astype(str).str.endswith(".png").any()),
        "clustering_unit": "patient_id (plan); lesion ids are reported only"}
    pad_pub = pd.DataFrame({"image_id": pm["img_id"], "lesion_id": pm["patient_id"].astype(str) + "_" + pm["lesion_id"].astype(str),
                            "patient_id": pm["patient_id"]})
    pad_lab = pm[["img_id", "diagnostic", "biopsed"]].rename(columns={"img_id": "image_id"})
    if len(pm) < min_images:
        raise RuntimeError(f"only {len(pm)} PAD-UFES-20 images matched their metadata (expected 2,298)")
    return pad_pub, pad_lab, pad_paths, prov_missing


def main(argv=None):
    from . import download as dl
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", required=True, help="scratch directory for downloads (deleted parts may be re-downloaded)")
    ap.add_argument("--public-key", required=True)
    args = ap.parse_args(argv)
    study, mapping = load_study(), load_label_mapping()
    raw = Path(args.raw)
    prov = {}

    # HAM10000
    prov["ham10000"] = dl.download_ham(raw / "ham")
    for z in ["HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip", "HAM10000_segmentations_lesion_tschandl.zip"]:
        with zipfile.ZipFile(raw / "ham" / z) as zf:
            zf.extractall(raw / "ham" / z.replace(".zip", ""))
    ham_meta = pd.read_csv(raw / "ham/HAM10000_metadata.csv").dropna(subset=["image_id"])
    need = {"lesion_id", "image_id", "dx", "dataset"}
    if not need <= set(ham_meta.columns) or len(ham_meta) != 10015:
        raise RuntimeError(f"unexpected HAM10000 metadata: {len(ham_meta)} rows, columns {list(ham_meta.columns)}")
    ham_img = {p.stem: p for p in (raw / "ham").rglob("ISIC_*.jpg")}
    ham_mask = {p.stem.replace("_segmentation", ""): p for p in (raw / "ham").rglob("*_segmentation.png")}
    if len(ham_img) != 10015:
        raise RuntimeError(f"HAM10000: {len(ham_img)} images found (expected 10,015)")
    if len(ham_mask) < 9000:
        raise RuntimeError(f"HAM10000: only {len(ham_mask)} lesion masks found")
    prov["ham10000"]["n_masks"] = len(ham_mask)

    externals = {}
    # BCN20000 (labels split off on arrival)
    recs = dl.isic_collection_records(249)
    pub, lab = dl.split_isic_records(recs)
    del recs
    pub = pd.DataFrame(pub)
    pub = pub[pub["image_type"].fillna("dermoscopic").str.lower().str.contains("dermoscopic")].reset_index(drop=True)
    lab = pd.DataFrame(lab)
    lab = lab[lab["image_id"].isin(pub["image_id"])]
    items = [(u, raw / "bcn" / f"{i}.jpg") for i, u in zip(pub["image_id"], pub["url"])]
    fails = dl.download_urls(items)
    if fails:
        raise RuntimeError(f"{len(fails)} BCN20000 images failed to download")
    externals["bcn20000"] = {"public": pub[["image_id", "lesion_id", "patient_id"]], "labels": lab,
                             "paths": {i: raw / "bcn" / f"{i}.jpg" for i in pub["image_id"]}}
    prov["bcn20000"] = {"n_records": len(pub), "licenses": pub["license"].value_counts().to_dict()}

    # PAD-UFES-20
    prov["padufes20"] = dl.download_pad(raw / "pad")
    prov_missing = {}
    for z in ["imgs_part_1.zip", "imgs_part_2.zip", "imgs_part_3.zip"]:
        with zipfile.ZipFile(raw / "pad" / z) as zf:
            zf.extractall(raw / "pad" / "imgs")
    pad_pub, pad_lab, pad_paths, prov_missing = load_pad_tables(raw / "pad")
    externals["padufes20"] = {"public": pad_pub, "labels": pad_lab, "paths": pad_paths}
    prov["padufes20"].update(prov_missing)

    report = prepare_from_tables(Path(args.out), ham_meta, ham_img, ham_mask, externals,
                                 Path(args.public_key).read_bytes(), study, mapping, prov)
    # remove raw external metadata that carries labels in clear text
    for f in (raw / "pad/metadata.csv",):
        if f.exists():
            f.unlink()
    shutil.rmtree(raw / "bcn", ignore_errors=True)
    print("done:", {k: v for k, v in report.items() if k in ("source_counts", "externals")})


if __name__ == "__main__":
    main()
