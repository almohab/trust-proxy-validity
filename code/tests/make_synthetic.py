"""Build small synthetic datasets that mimic the real raw inputs, then run the REAL
preparation code (prepare_derm.prepare_from_tables and prepare_histo.prepare) on them.
Used only to test the pipeline end to end on CPU. Never used for results.

  TPV_CONFIG_DIR=tests/configs python tests/make_synthetic.py --out tests_out
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from tpv.data import prepare_derm, prepare_histo
from tpv.data.seal import generate_keypair
from tpv.utils import load_label_mapping, load_study

PASS = "synthetic-test-passphrase"


def lesion_image(rng, malignant: bool, tint, size=120):
    bg = np.array(tint) + rng.normal(0, 8, 3)
    img = Image.new("RGB", (size, int(size * 0.75)), tuple(int(v) for v in np.clip(bg, 0, 255)))
    d = ImageDraw.Draw(img)
    cx, cy, r = size / 2 + rng.normal(0, 6), size * 0.375 + rng.normal(0, 4), rng.uniform(14, 26)
    col = (60, 30, 20) if malignant else (140, 90, 60)
    col = tuple(int(np.clip(c + rng.normal(0, 25), 0, 255)) for c in col)
    if malignant:
        pts = [(cx + (r + rng.normal(0, 6)) * np.cos(t), cy + (r + rng.normal(0, 6)) * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 14)]
        d.polygon(pts, fill=col)
    else:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    h, w = img.size[1], img.size[0]
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    tex = sum(rng.normal(0, 18) * np.sin(2 * np.pi * (rng.uniform(0.5, 3) * xx + rng.uniform(0.5, 3) * yy) + rng.uniform(0, 6))
              for _ in range(4))
    arr = np.asarray(img).astype(float) + tex[..., None] + rng.normal(0, 6, (h, w, 3))
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), mask


def make_derm(raw: Path, rng):
    raw.mkdir(parents=True, exist_ok=True)
    rows, img, msk = [], {}, {}
    dx_pool = ["nv", "nv", "nv", "bkl", "mel", "bcc", "akiec", "df", "vasc"]
    for les in range(220):
        dx = rng.choice(dx_pool)
        for k in range(1 + (rng.random() < 0.3)):
            iid = f"ISIC_{len(rows):07d}"
            im, m = lesion_image(rng, dx in ("mel", "bcc"), (200, 160, 140))
            im.save(raw / f"{iid}.jpg"); m.save(raw / f"{iid}_segmentation.png")
            img[iid], msk[iid] = raw / f"{iid}.jpg", raw / f"{iid}_segmentation.png"
            rows.append({"lesion_id": f"HAM_{les:07d}", "image_id": iid, "dx": dx, "dx_type": "histo", "age": 50,
                         "sex": "male", "localization": "back", "dataset": "vidir_modern" if les % 3 else "rosendahl"})
    ham = pd.DataFrame(rows)
    ext = {}
    # BCN-like (new hospital: colour shift)
    pub, lab, paths = [], [], {}
    for i in range(140):
        mal = rng.random() < 0.35
        im, _ = lesion_image(rng, mal, (180, 150, 160))
        iid = f"ISIC_9{i:06d}"; p = raw / f"{iid}.jpg"; im.save(p); paths[iid] = p
        pub.append({"image_id": iid, "lesion_id": f"IL_{i // 2}", "patient_id": None})
        d1 = "Malignant" if mal else ("Indeterminate" if rng.random() < 0.05 else "Benign")
        d3 = "Melanoma, NOS" if mal else "Nevus"
        conf = "histopathology" if rng.random() < (0.85 if mal else 0.45) else "single image expert consensus"
        lab.append({"image_id": iid, "diagnosis_1": d1, "diagnosis_3": d3, "melanocytic": True,
                    "diagnosis_confirm_type": conf})
    # one exact duplicate of a source image, which must be removed by pHash
    dup = ham.iloc[0]["image_id"]
    paths["ISIC_DUPLICATE"] = img[dup]
    pub.append({"image_id": "ISIC_DUPLICATE", "lesion_id": "IL_dup", "patient_id": None})
    lab.append({"image_id": "ISIC_DUPLICATE", "diagnosis_1": "Benign", "diagnosis_3": "Nevus", "melanocytic": True,
                "diagnosis_confirm_type": "histopathology"})
    ext["bcn20000"] = {"public": pd.DataFrame(pub), "labels": pd.DataFrame(lab), "paths": paths}
    # PAD-like (smartphone, strong shift)
    pub, lab, paths = [], [], {}
    for i in range(100):
        dg = rng.choice(["NEV", "SEK", "BCC", "MEL", "ACK", "SCC"])
        im, _ = lesion_image(rng, dg in ("BCC", "MEL", "SCC"), (150, 120, 110))
        iid = f"PAT_{i}_{i}_0.png"; p = raw / iid; im.save(p); paths[iid] = p
        pub.append({"image_id": iid, "lesion_id": str(i), "patient_id": f"PAT_{i // 2}"})
        # as in PAD-UFES-20: every cancer biopsy-proven, other lesions only partly
        lab.append({"image_id": iid, "diagnostic": dg, "biopsed": bool(dg in ("BCC", "MEL", "SCC") or rng.random() < 0.25)})
    ext["padufes20"] = {"public": pd.DataFrame(pub), "labels": pd.DataFrame(lab), "paths": paths}
    return ham, img, msk, ext


def make_histo_parquets(raw: Path, rng) -> list[Path]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    raw.mkdir(parents=True, exist_ok=True)
    tints = {0: (230, 170, 210), 3: (220, 160, 200), 4: (235, 175, 215), 1: (200, 150, 220), 2: (240, 190, 190)}
    files = []
    for split, centers in (("train", [0, 3, 4]), ("validation", [1]), ("test", [2])):
        recs = []
        for c in centers:
            for pat in range(2):
                for sl in range(5):
                    for k in range(40):
                        y = int(rng.random() < 0.5)
                        base = np.array(tints[c]) + rng.normal(0, 10, (24, 24, 3))
                        if y:
                            base[8:16, 8:16] -= 80 + rng.normal(0, 10)
                        b = io.BytesIO(); Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(b, "PNG")
                        recs.append({"image": {"bytes": b.getvalue(), "path": None}, "label": y, "center": c,
                                     "image_id": len(recs), "patient": c * 10 + pat, "node": sl,
                                     "x_coord": k, "y_coord": sl, "slide": c * 10 + pat * 5 + sl})
        f = raw / f"{split}-00000-of-00001.parquet"
        pq.write_table(pa.Table.from_pylist(recs), f)
        files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    (out / "keys").mkdir(parents=True, exist_ok=True)
    generate_keypair(out / "keys/private_key.pem", out / "keys/public_key.pem", PASS)
    pub = (out / "keys/public_key.pem").read_bytes()
    study, mapping = load_study(), load_label_mapping()
    ham, img, msk, ext = make_derm(out / "raw_derm", rng)
    r = prepare_derm.prepare_from_tables(out / "data_derm", ham, img, msk, ext, pub, study, mapping, {"synthetic": True})
    print("derm:", r["source_counts"], {k: (v["n_images"], v["n_removed_near_duplicate"]) for k, v in r["externals"].items()})
    files = make_histo_parquets(out / "raw_histo", rng)
    r = prepare_histo.prepare(out / "data_histo", files, pub, study)
    print("histo:", r["source_counts"], {k: v["n_images"] for k, v in r["externals"].items()})


if __name__ == "__main__":
    main()
