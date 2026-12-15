"""Freeze step: assemble every label-free result and hash it, together with all code and
configuration, into FREEZE_MANIFEST.json. Nothing after this point may change.

  python -m tpv.freeze --runs derm=/kaggle/input/tpv-runs-derm-a,/kaggle/input/tpv-runs-derm-b \
                       --runs histo=/kaggle/input/tpv-runs-histo \
                       --data derm=/kaggle/input/tpv-derm-data --data histo=/kaggle/input/tpv-histo-data \
                       --design /kaggle/input/tpv-pilot/design.json --out /kaggle/working/freeze
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import (PKG_ROOT, code_tree_hash, design_runs, is_valid_done, load_study, parse_run_id, read_json,
                    sha256_file, write_json)


def _flatten(prefix, d, out):
    for k, v in d.items():
        if isinstance(v, dict):
            _flatten(f"{prefix}{k}.", v, out)
        else:
            out[f"{prefix}{k}"] = v


def collect(mod: str, run_dirs: list[Path], data_dir: Path, design: dict | None, study: dict, out: Path) -> dict:
    wanted = design_runs(study, mod, design)
    found, rejected = {}, []
    for d in run_dirs:
        for p in d.glob(f"{mod}__*/DONE"):
            if is_valid_done(p.parent):
                found.setdefault(p.parent.name, p.parent)
            else:
                rejected.append(str(p.parent))   # pilot or test runs never enter the study
    missing = [r for r in wanted if r not in found]
    extra = sorted(set(found) - set(wanted))
    rows, mv_rows = [], []
    for rid in wanted:
        if rid not in found:
            continue
        res = read_json(found[rid] / "result.json")
        row = {"run_id": rid, **parse_run_id(rid), "family": res["family"], "arch_name": res["arch_name"]}
        _flatten("", res["proxies"], row)
        row.update({f"train_{k}": v for k, v in res["training"].items()})
        row.update({f"time_{k}": v for k, v in res["timing"].items()})
        rows.append(row)
        mv = read_json(found[rid] / "xai_multiverse.json")
        mv_rows.append({"run_id": rid, **mv})
    tab = pd.DataFrame(rows)
    # analysable configurations need >= 3 seeds
    nseed = tab.groupby("config")["seed"].nunique() if len(tab) else pd.Series(dtype=int)
    low = sorted(nseed[nseed < 3].index)
    (out / mod).mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / mod / "proxies_table.csv", index=False)
    pd.DataFrame(mv_rows).to_csv(out / mod / "multiverse_table.csv", index=False)

    # stack external logits per site, check alignment
    sites = sorted({p.name[len("preds_ext_"):-4] for rid in tab["run_id"] for p in found[rid].glob("preds_ext_*.npz")})
    for site in sites:
        L, idx0 = [], None
        for rid in tab["run_id"]:
            z = np.load(found[rid] / f"preds_ext_{site}.npz")
            if idx0 is None:
                idx0 = z["idx"]
            elif not np.array_equal(idx0, z["idx"]):
                raise RuntimeError(f"external index order differs for {rid} / {site}")
            L.append(z["logits"])
        np.savez_compressed(out / mod / f"ext_logits_{site}.npz", logits=np.stack(L), idx=idx0,
                            run_ids=np.array(tab["run_id"].tolist()))
    # ID validation / test logits (needed for ID-side bootstrap and checks)
    for split in ("val", "test"):
        L, idx0 = [], None
        for rid in tab["run_id"]:
            z = np.load(found[rid] / f"preds_{split}.npz")
            order = np.argsort(z["idx"])
            if idx0 is None:
                idx0 = z["idx"][order]
            L.append(z["logits"][order])
        np.savez_compressed(out / mod / f"id_logits_{split}.npz", logits=np.stack(L), idx=idx0,
                            run_ids=np.array(tab["run_id"].tolist()))
    # copy the data manifests that unsealing needs (no labels for externals)
    for f in ["prep_report.json", "manifests/source.csv"] + [f"manifests/ext_{s}.csv" for s in sites] + \
             [f"sealed/ext_{s}.sealed.json" for s in sites]:
        dst = out / mod / "data" / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(data_dir / f, dst)
    return {"n_wanted": len(wanted), "n_found": len(tab), "missing": missing, "extra_ignored": extra,
            "rejected_not_full_protocol": rejected,
            "configs_below_3_seeds": low, "sites": sites}


def write_code_snapshot(out: Path) -> str:
    """A byte-reproducible zip of every hashed code, configuration and notebook file, kept with the freeze."""
    import zipfile
    files = {k: v for k, v in code_tree_hash(PKG_ROOT).items() if k != "__tree__"}
    dst = out / "code_snapshot.zip"
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(files):
            zi = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, (PKG_ROOT / rel).read_bytes())
    return sha256_file(dst)


def write_manifest(out: Path, info: dict, design: dict | None) -> str:
    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name not in ("FREEZE_MANIFEST.json", "FREEZE_DIGEST.txt"):
            files[p.relative_to(out).as_posix()] = sha256_file(p)
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_version": load_study()["study"]["protocol_version"],
        "design": design,
        "test_mode": os.environ.get("TPV_TEST_MODE") == "1",
        "collections": info,
        "code": code_tree_hash(PKG_ROOT),
        "files": files,
        "statement": "All proxies, ID predictions, external logits, configs, label mapping, analysis plan and analysis "
                     "code are fixed by this manifest. External labels were sealed and have not been decrypted.",
    }
    write_json(manifest, out / "FREEZE_MANIFEST.json")
    digest = sha256_file(out / "FREEZE_MANIFEST.json")
    (out / "FREEZE_DIGEST.txt").write_text(digest + "\n")
    return digest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", required=True, help="modality=dir1,dir2")
    ap.add_argument("--data", action="append", required=True, help="modality=data_dir")
    ap.add_argument("--design", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    study = load_study()
    design = read_json(args.design) if args.design else None
    runs = {k: [Path(x) for x in v.split(",")] for k, v in (a.split("=", 1) for a in args.runs)}
    data = {k: Path(v) for k, v in (a.split("=", 1) for a in args.data)}
    out = Path(args.out)
    if (out / "FREEZE_MANIFEST.json").exists():
        raise SystemExit("a freeze already exists here; a new freeze needs a new directory and must be reported")
    out.mkdir(parents=True, exist_ok=True)
    info = {mod: collect(mod, runs[mod], data[mod], design, study, out) for mod in runs}
    for mod, i in info.items():
        print(f"{mod}: {i['n_found']}/{i['n_wanted']} runs; missing={len(i['missing'])}; configs<3 seeds={i['configs_below_3_seeds']}")
        if i["missing"] and not args.allow_missing:
            raise SystemExit(f"missing runs for {mod}: {i['missing'][:10]} ... rerun them, or pass --allow-missing "
                             f"(missing runs are then reported as protocol deviations)")
    write_code_snapshot(out)
    digest = write_manifest(out, info, design)
    print("\nFREEZE DIGEST (obtain an independent timestamp for it BEFORE unsealing; see docs/LOCK_CHECKLIST.md):\n" + digest)


if __name__ == "__main__":
    main()
