"""Downloads from the official sources, with checksum verification.

Sources (verified 14 Dec 2026):
  HAM10000   Harvard Dataverse doi:10.7910/DVN/DBW86T  (CC BY-NC 4.0)
  BCN20000   ISIC Archive collection 249               (CC-BY-NC per image)
  PAD-UFES-20 Mendeley Data doi:10.17632/zr7vgbcyr2.1  (CC BY 4.0); per-file links, else the Download All archive (v1.3)
  Camelyon17-WILDS  Hugging Face mirror wltjr1007/Camelyon17-WILDS, pinned revision
"""
from __future__ import annotations

import concurrent.futures as cf
import time
from pathlib import Path

import requests

from ..utils import md5_file, sha256_file

UA = {"User-Agent": "tpv-study/1.0 (research; contact via repository)"}

HAM_FILES = {  # Dataverse file id, md5
    "HAM10000_images_part_1.zip": (3172585, "4639bfa73ab251610530a97c898e6e46"),
    "HAM10000_images_part_2.zip": (3172584, "da43d6cc50f6613013be07e8986b384b"),
    "HAM10000_metadata.tab": (4338392, "8f85fb1aa29d80a2797247e434deb79d"),
    "HAM10000_segmentations_lesion_tschandl.zip": (3838943, "6e8d252e09cfdb0189199f15985a5b84"),
}

PAD_FILES = {  # Mendeley file id, sha256
    "imgs_part_1.zip": ("1cc2f71f-20a2-412d-b746-a9b9bc20c966", "0ab44f60938bf57445e12f518a8878954cc734e6b0aec6d01194e2d26b4b2dca"),
    "imgs_part_2.zip": ("559a60ed-5504-475d-996c-6a8bc253b5e7", "e2d9a3cbd58e823f5ae33163c48643e7d1b54ae3f9e145f01f8e9f16a363a60b"),
    "imgs_part_3.zip": ("34dcdf8e-e5f1-4b35-aa0b-5135051ff852", "ecc4ef10143a43e1d01cb736773148607a78b530417eb76f2c38ad24bf5d0d2c"),
    "metadata.csv": ("fa850265-57da-48f0-ba3e-998b3e44b1f6", "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"),
}


def _stream(url: str, dest: Path, retries: int = 5, params: dict | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120, headers=UA, params=params) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as e:  # pragma: no cover - network
            wait = 2 ** attempt
            print(f"  retry {attempt + 1}/{retries} for {dest.name} in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError(f"download failed: {url}")


def download_ham(dest: Path) -> dict:
    out = {}
    for name, (fid, md5) in HAM_FILES.items():
        target = dest / (name.replace(".tab", ".csv"))
        is_tab = name.endswith(".tab")
        need = (not target.exists()) or (not is_tab and md5_file(target) != md5)
        if need:
            params = {"format": "original"} if is_tab else None
            print(f"downloading {name}")
            _stream(f"https://dataverse.harvard.edu/api/access/datafile/{fid}", target, params=params)
        got = md5_file(target)
        # the .tab file is served in its original (csv) format, whose md5 differs from the ingested .tab
        ok = (got == md5) or name.endswith(".tab")
        if not ok:
            raise RuntimeError(f"md5 mismatch for {name}: {got} != {md5}")
        out[name] = {"path": str(target), "md5": got, "md5_expected": md5, "md5_ok": got == md5}
    return out


PAD_ARCHIVE_URL = "https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1"   # "Download All" on the dataset page


def _pad_from_archive(dest: Path) -> None:
    """v1.3: Mendeley refuses its per-file links from some cloud hosts (HTTP 403 from Kaggle, 14 Dec 2026)
    while its official "Download All" archive of the same version answers. Take the four files out of the
    archive; download_pad then checks each against its SHA-256 as usual."""
    import zipfile
    arc = dest / "pad_download_all.zip"
    _stream(PAD_ARCHIVE_URL, arc)
    with zipfile.ZipFile(arc) as z:
        names = z.namelist()
        for want in PAD_FILES:
            hit = [m for m in names if m.rsplit("/", 1)[-1] == want]
            if len(hit) != 1:
                raise RuntimeError(f"PAD-UFES-20 archive: expected one {want}, found {hit}")
            with z.open(hit[0]) as src, open(dest / want, "wb") as dst:
                while True:
                    b = src.read(1 << 22)
                    if not b:
                        break
                    dst.write(b)
    arc.unlink()


def download_pad(dest: Path) -> dict:
    out = {}
    dest.mkdir(parents=True, exist_ok=True)
    for name, (fid, sha) in PAD_FILES.items():
        target = dest / name
        if not (target.exists() and sha256_file(target) == sha):
            print(f"downloading {name}")
            try:
                _stream(f"https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/{fid}/file_downloaded",
                        target, retries=2)
            except RuntimeError:
                print("  per-file link refused; using Mendeley's Download All archive of the same version")
                _pad_from_archive(dest)
        got = sha256_file(target)
        if got != sha:
            raise RuntimeError(f"sha256 mismatch for {name}")
        out[name] = {"path": str(target), "sha256": got}
    return out


LABEL_FIELDS_ISIC = {"diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_5",
                     "diagnosis_confirm_type", "melanocytic", "benign_malignant", "diagnosis",
                     "mel_class", "mel_thick_mm", "mel_ulcer", "mel_mitotic_index", "nevus_type"}


def isic_collection_records(collection_id: int = 249, page_size: int = 100) -> list[dict]:
    """All image records of an ISIC collection (metadata includes diagnoses: split them off immediately)."""
    url = "https://api.isic-archive.com/api/v2/images/search/"
    params = {"collections": str(collection_id), "limit": page_size}
    recs = []
    while url:
        r = requests.get(url, params=params, headers=UA, timeout=120)
        r.raise_for_status()
        j = r.json()
        recs.extend(j["results"])
        url, params = j.get("next"), None
        if len(recs) % 2000 < page_size:
            print(f"  ISIC metadata: {len(recs)}/{j.get('count')}")
    return recs


def split_isic_records(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (public rows without any diagnostic field, label rows)."""
    pub, lab = [], []
    for r in recs:
        clin = dict(r.get("metadata", {}).get("clinical", {}))
        acq = r.get("metadata", {}).get("acquisition", {})
        labels = {k: clin.pop(k) for k in list(clin) if k in LABEL_FIELDS_ISIC}
        pub.append({
            "image_id": r["isic_id"],
            "lesion_id": clin.get("lesion_id"),
            "patient_id": clin.get("patient_id"),
            "image_type": acq.get("image_type"),
            "pixels_x": acq.get("pixels_x"), "pixels_y": acq.get("pixels_y"),
            "license": r.get("copyright_license"),
            "attribution": r.get("attribution"),
            "url": r["files"]["full"]["url"],
            "size": r["files"]["full"].get("size"),
        })
        lab.append({"image_id": r["isic_id"], **labels})
    return pub, lab


def download_urls(items: list[tuple[str, Path]], workers: int = 16) -> list[str]:
    """Parallel download of (url, dest) pairs; returns failures."""
    failures = []

    def one(item):
        url, dest = item
        if dest.exists() and dest.stat().st_size > 0:
            return None
        try:
            _stream(url, dest, retries=4)
            return None
        except Exception:
            return url

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, items)):
            if res:
                failures.append(res)
            if (i + 1) % 2000 == 0:
                print(f"  images: {i + 1}/{len(items)}")
    return failures


def download_camelyon_parquets(dest: Path, repo: str, revision: str) -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision) if f.endswith(".parquet")]
    out = []
    for f in sorted(files):
        p = hf_hub_download(repo, f, repo_type="dataset", revision=revision, local_dir=str(dest))
        out.append(Path(p))
    return out
