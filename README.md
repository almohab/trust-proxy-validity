# Do training-site trust scores predict performance at a new hospital?

Code, frozen outputs and results of a pre-specified external-validity study of explanation-trust (TRAX-style), calibration and corruption-robustness scores for medical image classifiers. The manuscript is submitted to *Array* (Elsevier); it is not included here.

**Authors:** Hadi Almohab (corresponding, hadi.almohab@nusaputra.ac.id), Adhi Kusnadi, Deshinta Arrova Dewi, Laila Fitriana, Deden Witarsyah, Anggy Pradiftha Junfithrana

## The question

On training-site data we measured, for every model, a TRAX-style explanation-trust score (aligned with the authors' public reference code; not an execution of that code), calibration error, Brier score, negative log-likelihood, AURC, retained AUROC under synthetic corruption and a plausibility score. We then asked whether these scores rank models by their performance at external sites **beyond what in-distribution (ID) AUROC already shows**.

- **Dermoscopy:** HAM10000 (training) → BCN20000 (primary external) and PAD-UFES-20 (secondary; smartphone photographs, not dermoscopy).
- **Histopathology:** Camelyon17-WILDS hospitals 0, 3, 4 (training) → hospitals 1 and 2.
- **Design actually run** (deviation D1, compute budget): 8 architectures × 2 augmentation regimes × 3 seeds = 16 configurations and 48 models per modality.
- **Primary analysis:** adjusted predictiveness, the Spearman correlation across configurations between a score and the residual of logit(external AUROC) after regression on logit(ID AUROC); two-way cluster bootstrap (B = 2000); equivalence margin ±0.30; Holm correction for secondary scores.

## Main results

| | Dermoscopy (BCN20000) | Histopathology (hospitals 1–2) |
|---|---|---|
| Adjusted predictiveness of the TRAX screening score (primary) | 0.02 (95% CI −0.46 to 0.51) | 0.04 (−0.26 to 0.47) |
| ID AUROC vs external AUROC, Spearman ρ | 0.34 (−0.23 to 0.78) | 0.50 (0.03 to 0.87) |
| Selection regret, choose 1 of 5 by TRAX vs by ID AUROC | 0.040 vs 0.020 | 0.002 vs 0.002 (hospital 1); 0.021 vs 0.003 (hospital 2) |

The primary result is inconclusive (neither excluding zero nor within ±0.30). No calibration or robustness score passed multiplicity correction for external AUROC. Choosing models by the TRAX score never reduced regret relative to ID AUROC. All estimates: `analysis/results/`. All deviations and execution notes: [`DEVIATIONS.md`](DEVIATIONS.md).

## Auditable procedural lock

External labels were encrypted to the author's public key during data preparation (`freeze/*/data/sealed/*.sealed.json`, RSA-3072 OAEP + Fernet). After training and scoring, every label-free output, the code, the configuration and the analysis plan were hashed into one manifest; its digest was timestamped (RFC 3161, DigiCert, 2026-12-15T05:46:32Z) before any label was decrypted. This is an auditable procedural lock, not blinding: the investigators knew the datasets and their published characteristics.

Check it yourself:

```bash
# 1. The digest is the SHA-256 of the manifest
python -c "import hashlib;print(hashlib.sha256(open('freeze/FREEZE_MANIFEST.json','rb').read()).hexdigest())"
cat commitment/FREEZE_DIGEST.txt        # d24e3e8588ddbbef6e8f2d219c584c3a454de7140768546397aaae639b54017d

# 2. Every frozen file matches the manifest
python - <<'PY'
import json, hashlib, pathlib
m = json.load(open("freeze/FREEZE_MANIFEST.json"))
for k, v in m["files"].items():
    p = pathlib.Path("freeze") / k
    print("MISSING" if not p.exists() else ("ok" if hashlib.sha256(p.read_bytes()).hexdigest() == v else "CHANGED"), k)
PY

# 3. The timestamp token certifies that digest file at 05:46:32 UTC on 15 Dec 2026
openssl ts -reply -in commitment/FREEZE_DIGEST.tsr -text    # message imprint = sha256(commitment/FREEZE_DIGEST.txt)
sha256sum commitment/FREEZE_DIGEST.txt                       # c1f3d197a6ec982b297090141b4b0771ebc4e8ed277d86942aed5edd479c3ec2

# 4. The code is the frozen code
python -c "import sys;sys.path.insert(0,'code/src');from tpv import utils;print(utils.code_tree_hash('code')['__tree__'])"
# d91818c77de4f34f3125acd1cf8a9bc126d34730c9ddf40fb944740f4a002225 (= "code" -> "__tree__" in the manifest)
```

`freeze/histo/data/manifests/source.csv` (SHA-256 `88dfa4f7cb6429a2c4abdb2bd1e01465d7a84a5de2197c6a71c72a89912e0d07`) is not redistributed because it lists Camelyon17 training-tile labels; notebook `code/notebooks/02_prepare_histopathology.ipynb` recreates it from the pinned public dataset. Step 2 therefore reports it as MISSING.

## Reproduce the statistics

The statistics need only files in this repository:

```bash
pip install -r code/requirements-local.txt
PYTHONPATH=code/src python -m tpv.analysis.stats --freeze freeze --unsealed unsealed --out results
```

The per-image external labels are not redistributed (dataset licences), so the supplementary reliability diagrams (`tpv.analysis.figures`) cannot be redrawn from this repository alone; the drawn figures are in `analysis/figures/`.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Analysis package `tpv` v1.3.1 (training ran with v1.3.0, identical except for how the code hash writes paths), configuration, analysis plan (`code/configs/analysis_plan.yaml`), notebooks 00–07, tests, `docs/` |
| `runners/` | The Kaggle runner notebooks that executed the package notebooks, and the local Windows scripts for the private timestamp and the unseal step |
| `freeze/` | Frozen label-free outputs: manifests (image identifiers, no external labels), training-site scores, ID and external logits, encrypted external labels, code snapshot, `FREEZE_MANIFEST.json` |
| `commitment/` | RFC 3161 timestamp token, TSA certificate, receipt |
| `unsealed/` | Unseal log, per-model external outcomes, bootstrap AUROC replicates (no per-image labels) |
| `analysis/` | Result tables, figures, run logs and checksums of the frozen analysis; `derived/` holds the post-unsealing descriptive and table scripts and the Holm check reported as execution note E7 |

## Data sources

HAM10000 (doi:10.7910/DVN/DBW86T), BCN20000 (ISIC Archive, collection 249), PAD-UFES-20 (doi:10.17632/zr7vgbcyr2.1), Camelyon17-WILDS (pinned Hugging Face revision in the code). No images are included. Licences: see [`DATA_LICENSE.md`](DATA_LICENSE.md).

## Use of AI tools

The protocol, the software and the notebooks were drafted with an AI assistant (Claude, Anthropic) under the author's direction. The assistant never had access to the private key or its passphrase; external labels were decrypted only by the author, on the author's own computer.
