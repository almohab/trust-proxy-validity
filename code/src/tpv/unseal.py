"""Unseal step: verify the freeze and its timestamp, decrypt external labels, compute external outcomes.

Recommended (keeps the private key offline): run on your own computer
  python -m tpv.unseal --freeze tpv-freeze --out unsealed \
         --commitment-file FREEZE_DIGEST.tsr --tsa-cert tsa.crt --private-key my_tpv_keys/private_key.pem
  (the passphrase is asked for interactively and never stored)
Alternative on Kaggle: the key and passphrase in Kaggle Secrets TPV_PRIVATE_KEY / TPV_KEY_PASSPHRASE.

The gate refuses to decrypt unless every frozen file, the code and the configuration match the freeze
manifest, and an RFC 3161 timestamp token whose message imprint equals SHA-256(FREEZE_DIGEST.txt) and
whose signature verifies is supplied (or, if you chose that option, a commitment URL).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .utils import (PKG_ROOT, code_tree_hash, load_analysis_plan, load_label_mapping, read_json, sha256_bytes,
                    sha256_file, write_json)


def verify_timestamp(token_path: Path, digest_file: Path, tsa_cert: Path | None) -> dict:
    """Check an RFC 3161 token (.tsr) against FREEZE_DIGEST.txt. Returns {ok, time_utc, problem, ...}."""
    import rfc3161ng
    from pyasn1.codec.der import decoder
    info = {"token_sha256": sha256_file(token_path), "tsa_cert_sha256": sha256_file(tsa_cert) if tsa_cert else None}
    try:
        resp, _ = decoder.decode(Path(token_path).read_bytes(), asn1Spec=rfc3161ng.TimeStampResp())
        tst = resp.time_stamp_token
        cert = Path(tsa_cert).read_bytes() if tsa_cert else None
        if cert is None:      # use the certificate embedded in the token (signature checked, signer not pinned)
            signed = tst.content
            cert = signed["certificates"][0][0]
            from pyasn1.codec.der import encoder
            cert = encoder.encode(cert)
            info["signer_certificate"] = "embedded in token (not independently supplied)"
        ok = rfc3161ng.check_timestamp(tst, certificate=cert, data=Path(digest_file).read_bytes(), hashname="sha256")
        info["time_utc"] = rfc3161ng.get_timestamp(tst).strftime("%Y-%m-%dT%H:%M:%SZ")
        info["ok"] = bool(ok)
    except Exception as e:   # wrong digest, bad signature, malformed token
        info["ok"] = False
        info["problem"] = f"{type(e).__name__}: {e}"
    return info


class UnsealGate:
    def __init__(self, freeze_dir: Path, commitment_url: str | None, allow_no_commitment: bool = False,
                 commitment_file: str | None = None, tsa_cert: str | None = None):
        self.freeze_dir = Path(freeze_dir)
        self.verified = False
        self.problems = []
        man_p = self.freeze_dir / "FREEZE_MANIFEST.json"
        if not man_p.exists():
            raise PermissionError("no FREEZE_MANIFEST.json: run tpv.freeze first")
        self.manifest = read_json(man_p)
        self.digest = sha256_file(man_p)
        dig_file = self.freeze_dir / "FREEZE_DIGEST.txt"
        if not dig_file.exists() or dig_file.read_text().strip() != self.digest:
            self.problems.append("FREEZE_DIGEST.txt missing or does not match the manifest")
        for rel, h in self.manifest["files"].items():
            p = self.freeze_dir / rel
            if not p.exists():
                self.problems.append(f"missing frozen file {rel}")
            elif sha256_file(p) != h:
                self.problems.append(f"frozen file changed: {rel}")
        if self.manifest.get("test_mode") and os.environ.get("TPV_TEST_MODE") != "1":
            self.problems.append("this freeze was made in synthetic test mode and cannot be used for the study")
        now = code_tree_hash(PKG_ROOT)
        if now["__tree__"] != self.manifest["code"]["__tree__"]:
            changed = sorted(k for k in set(now) | set(self.manifest["code"])
                             if k != "__tree__" and now.get(k) != self.manifest["code"].get(k))
            self.problems.append(f"code or configuration changed since freeze: {changed}")
        snap = self.freeze_dir / "code_snapshot.zip"
        if not snap.exists():
            self.problems.append("code_snapshot.zip missing from the freeze")
        else:
            import zipfile
            with zipfile.ZipFile(snap) as z:
                inside = {n: sha256_bytes(z.read(n)) for n in z.namelist()}
            frozen = {k: v for k, v in self.manifest["code"].items() if k != "__tree__"}
            if inside != frozen:
                self.problems.append("code snapshot in the freeze differs from the frozen code hashes")
        # commitment = independent, dated evidence that the digest existed before unsealing:
        # an RFC 3161 timestamp token (.tsr, hash only, nothing published), an embargoed registration URL,
        # or a public URL. At least one is required.
        self.commitment_file_sha256, self.timestamp = None, None
        if commitment_file:
            cf = Path(commitment_file)
            if not cf.exists():
                self.problems.append(f"commitment file not found: {cf}")
            else:
                self.commitment_file_sha256 = sha256_file(cf)
                self.timestamp = verify_timestamp(cf, dig_file, Path(tsa_cert) if tsa_cert else None)
                if not self.timestamp["ok"]:
                    self.problems.append("timestamp token does not certify this FREEZE_DIGEST.txt: "
                                         + self.timestamp.get("problem", "verification failed"))
        if not commitment_url and not commitment_file and not allow_no_commitment:
            self.problems.append("no commitment for the freeze digest was given (timestamp token file or URL)")
        self.commitment_url = commitment_url
        self.commitment_file = str(commitment_file) if commitment_file else None
        if self.problems:
            raise PermissionError("unseal refused:\n  - " + "\n  - ".join(self.problems))
        self.verified = True


def _private_key(path: str | None = None) -> tuple[bytes, str]:
    """Local file (recommended; passphrase asked interactively) or, on Kaggle, Kaggle Secrets."""
    path = path or os.environ.get("TPV_PRIVATE_KEY_FILE")
    if path:
        pw = os.environ.get("TPV_KEY_PASSPHRASE")
        if pw is None:
            import getpass
            pw = getpass.getpass("Passphrase of the private key: ")
        return Path(path).read_bytes(), pw
    try:
        from kaggle_secrets import UserSecretsClient
        sc = UserSecretsClient()
        return sc.get_secret("TPV_PRIVATE_KEY").encode(), sc.get_secret("TPV_KEY_PASSPHRASE")
    except Exception:
        raise RuntimeError("private key not found: pass --private-key (recommended, on your own computer) or set "
                           "the Kaggle Secrets TPV_PRIVATE_KEY and TPV_KEY_PASSPHRASE")


# ----------------------------------------------------------------------------- label mapping
def map_external(mod: str, site: str, lab: pd.DataFrame, mapping: dict, task: str) -> pd.Series:
    """Return labels 1 / 0 / NaN (excluded) indexed by image_id."""
    lab = lab.set_index("image_id")
    if mod == "histo":
        return lab["label"].astype(float)
    m = mapping["derm"][task].get(site, {})
    y = pd.Series(np.nan, index=lab.index)
    if task == "primary_histoconfirmed":       # P6: the primary labels, restricted to eligible lesions
        y = map_external(mod, site, lab.reset_index(), mapping, "primary")
        rule = mapping["derm"][task]["eligibility"][site]
        val = lab[rule["field"]].astype(str).str.strip().str.lower() if rule["field"] in lab else pd.Series("", index=lab.index)
        y[~val.isin([str(v).lower() for v in rule["equals_any"]])] = np.nan
        return y
    if site == "padufes20":
        d = lab["diagnostic"].astype(str)
        y[d.isin(m["positive"])] = 1
        y[d.isin(m["negative"])] = 0
        return y
    if site == "bcn20000":
        d1 = lab.get("diagnosis_1", pd.Series("", index=lab.index)).fillna("").astype(str)
        d3 = lab.get("diagnosis_3", pd.Series("", index=lab.index)).fillna("").astype(str)
        if task == "primary":
            y[d1.isin(m["positive_diagnosis_1"])] = 1
            y[d1.isin(m["negative_diagnosis_1"])] = 0
            y[d1.isin(m["exclude_diagnosis_1"])] = np.nan
            for s in m["exclude_diagnosis_3_contains"]:
                y[d3.str.contains(s, regex=False)] = np.nan
        else:
            for s in m["positive_diagnosis_3_contains"]:
                y[d3.str.contains(s, regex=False)] = 1
            for s in m["negative_diagnosis_3_contains"]:
                y[d3.str.contains(s, regex=False)] = 0
        return y
    raise KeyError(site)


def site_groups(mod: str, site: str, man: pd.DataFrame, plan: dict) -> np.ndarray:
    col = plan["units"]["per_model_metric_clustering"].get(site) or plan["units"]["per_model_metric_clustering"]["histo"]
    if col not in man or man[col].isna().all():
        col = "lesion_id" if "lesion_id" in man else "image_id"
    g = man[col].astype(str).where(man[col].notna(), man["image_id"].astype(str))
    return g.to_numpy()


def unseal(freeze_dir: Path, out: Path, gate: UnsealGate, B: int | None = None, key_file: str | None = None) -> dict:
    from .data.seal import load_external_labels
    plan, mapping = load_analysis_plan(), load_label_mapping()
    B = B or plan["bootstrap"]["B"]
    priv, pw = _private_key(key_file)
    out.mkdir(parents=True, exist_ok=True)
    log = {"unsealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "freeze_digest": gate.digest,
           "commitment_url": gate.commitment_url, "commitment_file": gate.commitment_file,
           "commitment_file_sha256": gate.commitment_file_sha256, "timestamp": gate.timestamp, "sites": {}}
    rows = []
    for mod in [d.name for d in sorted(freeze_dir.iterdir()) if d.is_dir() and (d / "proxies_table.csv").exists()]:
        prox = pd.read_csv(freeze_dir / mod / "proxies_table.csv").set_index("run_id")
        tasks = ["primary"] + (["secondary_mel_vs_nev", "primary_histoconfirmed"] if mod == "derm" else [])
        for f in sorted((freeze_dir / mod).glob("ext_logits_*.npz")):
            site = f.stem[len("ext_logits_"):]
            z = np.load(f, allow_pickle=False)
            logits, idx, run_ids = z["logits"], z["idx"], [str(r) for r in z["run_ids"]]
            man = pd.read_csv(freeze_dir / mod / "data" / f"manifests/ext_{site}.csv").set_index("idx").loc[idx].reset_index()
            lab = load_external_labels(freeze_dir / mod / "data" / f"sealed/ext_{site}.sealed.json", priv, pw, _gate_token=gate)
            for task in tasks:
                y = map_external(mod, site, lab, mapping, task).reindex(man["image_id"]).to_numpy()
                ok = ~np.isnan(y)
                yy = y[ok].astype(int)
                groups = site_groups(mod, site, man[ok], plan)
                np.savez_compressed(out / f"labels_{mod}_{site}_{task}.npz", idx=idx[ok], y=yy, groups=groups)
                key = f"{mod}|{site}|{task}"
                log["sites"][key] = {"n_images": int(len(y)), "n_scored": int(ok.sum()), "n_excluded": int((~ok).sum()),
                                     "n_pos": int(yy.sum()), "n_neg": int(len(yy) - yy.sum()),
                                     "n_clusters": int(len(np.unique(groups)))}
                if task == "primary_histoconfirmed":
                    yp = map_external(mod, site, lab, mapping, "primary").reindex(man["image_id"]).to_numpy()
                    mpc = mapping["derm"][task]["min_per_class"]
                    log["sites"][key].update({
                        "n_primary_scored": int((~np.isnan(yp)).sum()),
                        "n_not_confirmed": int((~np.isnan(yp)).sum() - ok.sum()),
                        "estimable": bool(yy.sum() >= mpc and len(yy) - yy.sum() >= mpc), "min_per_class": mpc})
                    if not log["sites"][key]["estimable"]:
                        continue
                # per-run outcomes
                for r, rid in enumerate(run_ids):
                    pr = prox.loc[rid]
                    L = logits[r][ok]
                    m1 = M.all_metrics(L, yy, 15, 1.0, float(pr["threshold_sens90"]))
                    mts = M.all_metrics(L, yy, 15, float(pr["temperature"]))
                    rows.append({"run_id": rid, "modality": mod, "site": site, "task": task,
                                 "ext_auroc": m1["auroc"], "ext_auroc_drop": m1["auroc"] - pr["id_auroc"],
                                 "ext_ece": m1["ece"], "ext_ece_pos": m1["ece_pos"], "ext_brier": m1["brier"],
                                 "ext_nll": m1["nll"], "ext_aurc": m1["aurc"],
                                 "ext_sens_at_id_threshold": m1["sens_at_thr"], "ext_spec_at_id_threshold": m1["spec_at_thr"],
                                 "ext_ece_ts": mts["ece"], "ext_brier_ts": mts["brier"]})
                # two-way bootstrap ingredient: AUROC of every run on shared cluster resamples
                P = np.stack([M.probs(logits[r][ok])[:, 1] for r in range(len(run_ids))], 1)
                reps = M.cluster_bootstrap_indices(groups, B, plan["bootstrap"]["seed"] + int(sha256_bytes(key.encode())[:6], 16) % 1000)
                boot = np.empty((B, len(run_ids)), dtype=np.float32)
                for b, ii in enumerate(reps):
                    boot[b] = M.auroc_many(yy[ii], P[ii]) if 0 < yy[ii].sum() < len(ii) else np.nan
                np.savez_compressed(out / f"boot_auroc_{mod}_{site}_{task}.npz", boot=boot, run_ids=np.array(run_ids))
            del lab
    pd.DataFrame(rows).to_csv(out / "outcomes_table.csv", index=False)
    write_json(log, out / "UNSEAL_LOG.json")
    return log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commitment-url", default=None, help="embargoed registration or other URL holding the digest")
    ap.add_argument("--commitment-file", default=None, help="RFC 3161 timestamp token (.tsr) of FREEZE_DIGEST.txt")
    ap.add_argument("--tsa-cert", default=None, help="certificate of the timestamp authority (e.g. FreeTSA tsa.crt)")
    ap.add_argument("--private-key", default=None, help="private_key.pem on your own computer (recommended)")
    ap.add_argument("--allow-no-commitment", action="store_true", help="testing only; recorded in UNSEAL_LOG")
    ap.add_argument("--B", type=int, default=None)
    args = ap.parse_args(argv)
    gate = UnsealGate(Path(args.freeze), args.commitment_url, args.allow_no_commitment, args.commitment_file,
                      args.tsa_cert)
    if gate.timestamp:
        print("timestamp verified:", gate.timestamp["time_utc"], "UTC")
    log = unseal(Path(args.freeze), Path(args.out), gate, args.B, args.private_key)
    log["allow_no_commitment"] = bool(args.allow_no_commitment)
    write_json(log, Path(args.out) / "UNSEAL_LOG.json")
    print("unsealed:", {k: v["n_scored"] for k, v in log["sites"].items()})


if __name__ == "__main__":
    main()
