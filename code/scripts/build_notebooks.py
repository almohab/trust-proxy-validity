"""Generate the Kaggle notebooks in notebooks/ (run: python scripts/build_notebooks.py)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = r'''# --- common setup (do not edit): find the code, install pinned packages, define helpers
import os, sys, subprocess, glob, json, pathlib, zipfile, importlib.util
NEED = __NEED__
WORK = '/kaggle/working'
SCRATCH = '/kaggle/tmp' if os.path.isdir('/kaggle/tmp') else '/tmp/tpv_scratch'
os.makedirs(SCRATCH, exist_ok=True)
cands = glob.glob('/kaggle/input/**/src/tpv/__init__.py', recursive=True)
if not cands:   # Kaggle kept the upload as a .zip: extract it to scratch
    zips = [z for z in glob.glob('/kaggle/input/**/*.zip', recursive=True)
            if any(n.endswith('src/tpv/__init__.py') for n in zipfile.ZipFile(z).namelist())]
    assert len(zips) == 1, f'attach the tpv-code dataset (found zips: {zips})'
    zipfile.ZipFile(zips[0]).extractall(f'{SCRATCH}/code')
    cands = glob.glob(f'{SCRATCH}/code/**/src/tpv/__init__.py', recursive=True)
assert len(cands) == 1, f'attach exactly one copy of the tpv-code dataset (found {cands})'
CODE = str(pathlib.Path(cands[0]).parents[2])
os.environ['PYTHONPATH'] = f"{CODE}/src:" + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, f"{CODE}/src")
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements.txt'])
if r.returncode:
    print('WARNING: pip install failed (is Internet on?). Checking that the needed packages are present anyway.')
missing = [m for m in NEED if importlib.util.find_spec(m) is None]
assert not missing, f'missing packages {missing}: turn Internet on (Settings > Internet) and run again'
if 'timm' in NEED:
    import timm
    assert timm.__version__ == '1.0.32', f'timm {timm.__version__} is not 1.0.32: turn Internet on and run again'
import tpv, torch
from tpv.utils import env_info, code_tree_hash
print('code at', CODE, '| code tree', code_tree_hash()['__tree__'][:16])
print(json.dumps(env_info(), indent=1))

def _reports():
    out = {}
    for p in glob.glob('/kaggle/input/**/prep_report.json', recursive=True):
        out.setdefault(json.load(open(p)).get('modality'), []).append(str(pathlib.Path(p).parent))
    return out

def data_dir(mod):
    # prepared-data folder of a modality, found by its prep_report.json (not by the dataset name)
    hits = _reports().get(mod, [])
    assert len(hits) == 1, f'attach exactly one prepared {mod} dataset (found {hits})'
    return hits[0]

def find_file(name):
    hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))
    assert len(hits) == 1, f'expected one {name} among the attached datasets, found {hits}'
    return hits[0]

def runs_dirs(mod):
    # folders of earlier study runs; pilot runs are excluded
    return sorted({str(pathlib.Path(p).parents[1]) for p in glob.glob(f'/kaggle/input/**/{mod}__*/DONE', recursive=True)
                   if 'pilot_runs' not in p and 'pilot_repeat' not in p})

def sh(cmd):
    print('$', cmd); r = subprocess.run(cmd, shell=True, env=os.environ.copy())
    if r.returncode: raise SystemExit(f'command failed ({r.returncode}); see the messages above')
'''


def find_input(name):
    return f"[p for p in glob.glob('/kaggle/input/{name}*')][0]"


GPU_NEED = "['timm', 'yaml', 'cryptography', 'pandas', 'scipy']"
PREP_NEED = "['imagehash', 'cryptography', 'huggingface_hub', 'pyarrow', 'yaml', 'requests']"
CPU_NEED = "['cryptography', 'yaml', 'pandas', 'scipy', 'statsmodels', 'matplotlib']"
UNSEAL_NEED = "['cryptography', 'yaml', 'pandas', 'scipy', 'rfc3161ng']"


def nb(name, title, cells, need=GPU_NEED):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(title), nbf.v4.new_code_cell(SETUP.replace("__NEED__", need))]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, NB / name)


ORDER = ("**Run order (pilot phase):** 01 -> 02 -> 00 -> 03. Notebooks 04-07 only after you have approved full "
         "training in writing.")

nb("00_gpu_timing_pilot.ipynb",
   "# 00 GPU timing pilot and design decision (third in the pilot order)\n"
   + ORDER + "\n\n"
   "Settings: Accelerator **GPU T4 x2**, Internet **on**. Attach: `tpv-code`, `tpv-derm-data`, `tpv-histo-data` "
   "(made by notebooks 01 and 02, so the projection uses the exact image counts).\n\n"
   "Measures training and inference throughput and the full explanation (TRAX) cost per image for all 16 "
   "architectures, projects GPU-hours, and writes `design.json` by the pre-specified label-blind rule in "
   "`configs/study.yaml`. The design is provisional until the real-data pilot (03) and your approval.",
   [("code", "BUDGET_GPU_HOURS = 110   # your realistic single-GPU-hour budget for the whole study\n"
             "rep = _reports()\n"
             "assert 'derm' in rep and 'histo' in rep, 'attach tpv-derm-data and tpv-histo-data (notebooks 01 and 02 first)'\n"
             "extra = f\" --derm-data {rep['derm'][0]} --histo-data {rep['histo'][0]}\"\n"
             "sh(f'python -m tpv.pilot --out {WORK}/pilot --budget-hours {BUDGET_GPU_HOURS}' + extra)"),
    ("code", "import pandas as pd\nprint(pd.read_csv(f'{WORK}/pilot/pilot_per_arch.csv').round(4).to_string())\n"
             "print(pd.DataFrame(json.load(open(f'{WORK}/pilot/pilot_timing.json'))['options']).to_string())\n"
             "print(json.load(open(f'{WORK}/pilot/design.json')))\nprint('TIMING PILOT OK')"),
    ("md", "**Save Version** (Save & Run All). When it has finished, download `pilot/pilot_timing.json`, "
           "`pilot/pilot_per_arch.csv` and `pilot/design.json` and send them to me. **Do not create the tpv-pilot dataset yet:** "
           "the design is confirmed only after the real-data pilot (03) and your approval.")])

nb("01_prepare_dermoscopy.ipynb",
   "# 01 Prepare dermoscopy data: HAM10000 (source), BCN20000 and PAD-UFES-20 (external) (first in the pilot order)\n"
   + ORDER + "\n\n"
   "Settings: Accelerator **None** (saves GPU quota), Internet **on**. Attach: `tpv-code`, `tpv-public-key`.\n\n"
   "Downloads from the official sources with checksums; external labels are split off on arrival and encrypted "
   "with your public key. No external label is ever written in plain text. Keep this notebook **private**: one "
   "cell shows near-duplicate image pairs for checking, and the dataset licences do not allow publishing images.",
   [("code", "PUB = find_file('public_key.pem')\n"
             "sh(f'python -m tpv.data.prepare_derm --out {WORK}/data_derm --raw {SCRATCH}/raw_derm --public-key {PUB}')"),
    ("code", "r = json.load(open(f'{WORK}/data_derm/prep_report.json'))\n"
             "keys = ['source_counts', 'source_identifiers', 'source_cross_lesion_near_duplicates', 'largest_merged_group', 'externals', 'provenance']\n"
             "print(json.dumps({k: r[k] for k in keys if k in r}, indent=1, default=str)[:20000])\n"
             "print('WARNING:', r['dedup_warning']) if 'dedup_warning' in r else print('no deduplication warning')\n"
             "sh(f'python -m tpv.check data {WORK}/data_derm')   # schema, counts, no label columns, sealed files present\n"
             "print('DERMOSCOPY PREPARATION OK')"),
    ("code", "# visual check of near-duplicate pairs inside HAM10000, if any (private notebook only)\n"
             "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
             "A = np.load(f'{WORK}/data_derm/arrays/source.u8.npy', mmap_mode='r')\n"
             "pp = pd.read_csv(f'{WORK}/data_derm/manifests/source_near_duplicate_pairs.csv').head(8)\n"
             "for _, r in pp.iterrows():\n"
             "    f, ax = plt.subplots(1, 2, figsize=(4, 2)); ax[0].imshow(A[r.idx_a]); ax[1].imshow(A[r.idx_b]); [a.axis('off') for a in ax]; plt.show()"),
    ("code", "sh(f'rm -rf {SCRATCH}/raw_derm')  # remove raw downloads (BCN/PAD metadata contain labels)"),
    ("md", "**Save Version**. When it has finished, open the notebook's **Output** tab and use **New Dataset** to make "
           "a **private** dataset named **tpv-derm-data** from it. Download `data_derm/prep_report.json` and send it to me "
           "together with the printed check (output of the check cell).")], need=PREP_NEED)

nb("02_prepare_histopathology.ipynb",
   "# 02 Prepare Camelyon17-WILDS patches (second in the pilot order)\n"
   + ORDER + "\n\n"
   "Settings: Accelerator **None**, Internet **on**. Attach: `tpv-code`, `tpv-public-key`. Downloads ~10.7 GB from the "
   "pinned Hugging Face revision and checks the official WILDS split sizes before anything else. Checks that no patient "
   "appears in two hospitals and that no source patient appears in an external hospital.",
   [("code", "PUB = find_file('public_key.pem')\n"
             "sh(f'python -m tpv.data.prepare_histo --out {WORK}/data_histo --raw {SCRATCH}/raw_histo --public-key {PUB}')"),
    ("code", "r = json.load(open(f'{WORK}/data_histo/prep_report.json'))\n"
             "keys = ['rows_per_center', 'mirror_counts', 'source_counts', 'id_test_patients', 'patients_per_center', 'slides_per_split', 'separation', 'externals']\n"
             "print(json.dumps({k: r[k] for k in keys if k in r}, indent=1, default=str))\n"
             "sh(f'python -m tpv.check data {WORK}/data_histo')\nprint('HISTOPATHOLOGY PREPARATION OK')"),
    ("code", "sh(f'rm -rf {SCRATCH}/raw_histo')"),
    ("md", "**Save Version**. Make a **private** dataset **tpv-histo-data** from the output (about 2 GB). "
           "Send me `data_histo/prep_report.json` and the printed check.")], need=PREP_NEED)

nb("03_pilot_real_runs.ipynb",
   "# 03 Real-data pilot: 2 models per modality, then a repeat run (fourth in the pilot order)\n"
   + ORDER + "\n\n"
   "Settings: **GPU T4 x2**, Internet **on**. Attach: `tpv-code`, `tpv-derm-data`, `tpv-histo-data`.\n\n"
   "Runs the full per-run pipeline on real images (training, ID metrics, corruptions, explanations, external "
   "predictions WITHOUT labels, checkpoint) and measures wall-clock time per step. ResNet-18 trains for 3 epochs "
   "(dermoscopy) or 2 epochs (histopathology) so convergence can be seen; ViT-S for 1 epoch. Then the dermoscopy "
   "ResNet-18 run is repeated to check reproducibility. Pilot runs are shortened runs: the code marks them as such "
   "and **never** uses them in the study.",
   [("code", "D = data_dir('derm'); H = data_dir('histo')\n"
             "sh(f'python -m tpv.run --modality derm --data {D} --out {WORK}/pilot_runs --runs derm__resnet18__standard__s0 --max-epochs 3 --workers 4')\n"
             "sh(f'python -m tpv.run --modality derm --data {D} --out {WORK}/pilot_runs --runs derm__vits__strong__s0 --max-epochs 1 --workers 4')\n"
             "sh(f'python -m tpv.run --modality histo --data {H} --out {WORK}/pilot_runs --runs histo__resnet18__standard__s0 --max-epochs 2 --workers 4')\n"
             "sh(f'python -m tpv.run --modality histo --data {H} --out {WORK}/pilot_runs --runs histo__vits__strong__s0 --max-epochs 1 --workers 4')"),
    ("code", "import pandas as pd, numpy as np\nrows = []\nfor p in sorted(glob.glob(f'{WORK}/pilot_runs/*/result.json')):\n"
             "    r = json.load(open(p)); rd = os.path.dirname(p)\n"
             "    log = pd.read_csv(f'{rd}/train_log.csv')\n"
             "    ck = f'{rd}/checkpoint_fp16.pt'\n"
             "    rows.append({'run': r['run_id'], 'epochs': len(log), **{f'{k}_min': round(v / 60, 2) for k, v in r['timing'].items()},\n"
             "                 'gpu_peak_gib': None if r.get('gpu_peak_gib') is None else round(r['gpu_peak_gib'], 2),\n"
             "                 'id_auroc': round(r['proxies']['id_auroc'], 3), 'trax_screening': round(r['proxies']['trax_screening'], 3),\n"
             "                 'checkpoint_mb': round(os.path.getsize(ck) / 2**20, 1) if os.path.exists(ck) else None,\n"
             "                 'external_images': r['external_n']})\n"
             "    print(r['run_id'], 'training log:'); print(log.round(4).to_string(index=False))\n"
             "summary = pd.DataFrame(rows); print(summary.to_string()); summary.to_csv(f'{WORK}/pilot_summary.csv', index=False)\n"
             "errs = glob.glob(f'{WORK}/pilot_runs/*/ERROR*')\nfor p in errs: print(open(p).read()[-3000:])\n"
             "print('PILOT OK' if len(rows) == 4 and not errs else 'PILOT HAS PROBLEMS')"),
    ("code", "# checkpoint reload, and external-label protection: prediction files hold logits and indices only\n"
             "import torch\nfor ck in sorted(glob.glob(f'{WORK}/pilot_runs/*/checkpoint_fp16.pt')):\n"
             "    sd = torch.load(ck, map_location='cpu'); print('checkpoint loads:', os.path.basename(os.path.dirname(ck)), len(sd), 'tensors')\n"
             "for f in sorted(glob.glob(f'{WORK}/pilot_runs/*/preds_ext_*.npz')):\n"
             "    keys = sorted(np.load(f).files); assert keys == ['idx', 'logits'], (f, keys)\n"
             "print('external prediction files contain no labels')\n"
             "sh(f'python -m tpv.check data {D} > /dev/null && python -m tpv.check data {H} > /dev/null && echo DATA STILL LABEL-FREE')"),
    ("code", "# reproducibility: repeat the dermoscopy ResNet-18 run in a fresh folder and compare its outputs\n"
             "sh(f'python -m tpv.run --modality derm --data {D} --out {WORK}/pilot_repeat --runs derm__resnet18__standard__s0 --max-epochs 3 --workers 4')\n"
             "A_, B_ = f'{WORK}/pilot_runs/derm__resnet18__standard__s0', f'{WORK}/pilot_repeat/derm__resnet18__standard__s0'\n"
             "d = {s: float(np.abs(np.load(f'{A_}/preds_{s}.npz')['logits'] - np.load(f'{B_}/preds_{s}.npz')['logits']).max()) for s in ('val', 'test')}\n"
             "pa, pb = json.load(open(f'{A_}/result.json'))['proxies'], json.load(open(f'{B_}/result.json'))['proxies']\n"
             "d['max_abs_proxy_diff'] = max(abs(pa[k] - pb[k]) for k in pa if isinstance(pa[k], (int, float)) and isinstance(pb.get(k), (int, float)))\n"
             "json.dump(d, open(f'{WORK}/determinism.json', 'w'), indent=1); print(d)\n"
             "print('REPRODUCIBLE' if max(d['val'], d['test']) < 1e-3 else 'NOT BIT-REPRODUCIBLE (send me these numbers)')"),
    ("md", "**Save Version**. Download `pilot_summary.csv`, `determinism.json`, the four `pilot_runs/*/result.json` and "
           "`pilot_runs/*/train_log.csv` files (easiest: the whole output as one zip, but leave out the `.pt` checkpoints), "
           "and send them to me. Do **not** make a dataset from this output.")])

nb("04_train_and_proxies.ipynb",
   "# 04 Train models and compute label-free outputs (ONLY after your written approval of full training)\n"
   "Settings: **GPU T4 x2**, Internet on (pretrained weights). Attach: `tpv-code`, `tpv-pilot`, the modality data set, and "
   "every earlier output dataset of this notebook (`tpv-runs-<modality>-*`) so finished runs are skipped.\n\n"
   "Two worker processes run in parallel, one per GPU. A run is started only if its pilot-based time estimate fits "
   "before `HOURS`; a run that started finishes and writes `DONE`. No external label exists anywhere in this notebook.",
   [("code", "MODALITY = 'derm'      # 'derm' or 'histo'\nHOURS = 10.5          # Kaggle sessions stop at 12 h\n"
             "DATA = data_dir(MODALITY)\n"
             "DESIGN = find_file('design.json'); PILOT_CSV = find_file('pilot_per_arch.csv')\n"
             "DONE = ','.join(runs_dirs(MODALITY))\n"
             "OUT = f'{WORK}/runs'; os.makedirs(OUT, exist_ok=True)\n"
             "print('design:', open(DESIGN).read(), '\\nskip runs found in:', DONE or 'none')"),
    ("code", "procs = []\nfor g in range(torch.cuda.device_count()):\n"
             "    cmd = (f'python -m tpv.run --modality {MODALITY} --data {DATA} --out {OUT} --runs design --design {DESIGN} '\n"
             "           f'--shard {g}/{torch.cuda.device_count()} --gpu {g} --hours {HOURS} --workers 2 --done-dirs \"{DONE}\" --pilot-csv {PILOT_CSV}')\n"
             "    procs.append(subprocess.Popen(cmd + f' > {WORK}/worker{g}.log 2>&1', shell=True, env=os.environ.copy()))\n"
             "for p in procs: p.wait()\nprint(open(f'{WORK}/worker0.log').read()[-3000:])"),
    ("code", "dirs = ' '.join([OUT] + [d for d in DONE.split(',') if d])\n"
             "sh(f'python -m tpv.check runs {dirs} --design {DESIGN} --modality {MODALITY}')"),
    ("md", "**Save Version**, then create a private dataset **tpv-runs-<modality>-<n>** (n = 1, 2, ...) from the output. "
           "Repeat this notebook (attaching all earlier tpv-runs datasets) until every run is done for both modalities.")])

nb("05_freeze.ipynb",
   "# 05 Freeze (point of no return)\n"
   "Settings: CPU. Attach: `tpv-code`, `tpv-pilot`, `tpv-derm-data`, `tpv-histo-data`, and all `tpv-runs-*` datasets.\n\n"
   "Collects every label-free output, checks completeness, keeps a byte-exact snapshot of the code, and hashes outputs, "
   "code, configuration and analysis plan into `FREEZE_MANIFEST.json`. Read docs/LOCK_CHECKLIST.md first.",
   [("code", "DESIGN = find_file('design.json')\n"
             "rd = ','.join(runs_dirs('derm')); rh = ','.join(runs_dirs('histo'))\n"
             "D = data_dir('derm'); H = data_dir('histo')\n"
             "sh(f'python -m tpv.freeze --runs derm={rd} --runs histo={rh} --data derm={D} --data histo={H} --design {DESIGN} --out {WORK}/freeze')"),
    ("code", "print('FREEZE DIGEST:', open(f'{WORK}/freeze/FREEZE_DIGEST.txt').read())"),
    ("md", "1. **Save Version**; create the private dataset **tpv-freeze** from `freeze/`.\n"
           "2. Download `freeze/FREEZE_DIGEST.txt` to your computer and run `python scripts/timestamp_freeze.py FREEZE_DIGEST.txt` "
           "(private RFC 3161 timestamp; only a hash leaves your computer). Keep `FREEZE_DIGEST.tsr` and `tsa.crt`.\n"
           "3. Do not change any file in `tpv-code` from now on.")],
   need=CPU_NEED)

nb("06_unseal_and_score.ipynb",
   "# 06 Unseal external labels (Kaggle route; the recommended route is on your own computer)\n"
   "**Recommended instead:** run the unseal on your own computer so the private key never leaves it "
   "(docs/LOCK_CHECKLIST.md, section D). Use this notebook only if you accept placing the private key in Kaggle "
   "Secrets for the duration of one session.\n\n"
   "Settings: CPU, Internet on. Attach: `tpv-code` (the same version as at freeze), `tpv-freeze`, and a private dataset "
   "`tpv-commitment` holding `FREEZE_DIGEST.tsr` and `tsa.crt`. Add Kaggle Secrets (Add-ons > Secrets): `TPV_PRIVATE_KEY` "
   "(full text of private_key.pem) and `TPV_KEY_PASSPHRASE`. The gate refuses to decrypt if any frozen file, code file "
   "or configuration changed, or if the timestamp does not certify this freeze.",
   [("code", "F = os.path.dirname(find_file('FREEZE_MANIFEST.json'))\n"
             "TSR = find_file('FREEZE_DIGEST.tsr'); CERT = find_file('tsa.crt')\n"
             "sh(f'python -m tpv.unseal --freeze {F} --out {WORK}/unsealed --commitment-file {TSR} --tsa-cert {CERT}')"),
    ("code", "print(open(f'{WORK}/unsealed/UNSEAL_LOG.json').read())"),
    ("md", "**Save Version**; create the private dataset **tpv-unsealed**. Then delete the two Kaggle Secrets.")],
   need=UNSEAL_NEED)

nb("07_analysis_and_figures.ipynb",
   "# 07 Pre-registered analysis and figures\n"
   "Settings: CPU. Attach: `tpv-code`, `tpv-freeze`, `tpv-unsealed` (or the unsealed folder you produced on your "
   "computer, uploaded as a private dataset). Runtime: roughly 30-120 min on CPU (B = 2000).",
   [("code", "F = os.path.dirname(find_file('FREEZE_MANIFEST.json'))\n"
             "U = os.path.dirname(find_file('outcomes_table.csv'))\n"
             "sh(f'python -m tpv.analysis.stats --freeze {F} --unsealed {U} --out {WORK}/results')\n"
             "sh(f'python -m tpv.analysis.figures --freeze {F} --unsealed {U} --results {WORK}/results --out {WORK}/figures')"),
    ("code", "import pandas as pd\nap = pd.read_csv(f'{WORK}/results/H2_H3_adjusted_predictiveness.csv')\n"
             "print(ap[(ap.kind=='AP') & (ap.site=='pooled')][['modality','proxy','estimate','ci_low','ci_high','p_boot','p_holm','equivalent_within_sesoi']].round(3).to_string())"),
    ("md", "**Save Version** and send me the `results/` and `figures/` folders (or the output zip). I then write the results "
           "and manuscript from these files only.")], need=CPU_NEED)
print("notebooks written to", NB)
