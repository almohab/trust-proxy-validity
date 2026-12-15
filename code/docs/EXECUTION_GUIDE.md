# Execution guide (Kaggle), for a first-time Kaggle user — package v1.2

**Current phase: real-data pilot only.** Do Part A once, then run the four pilot notebooks in this order:

| Step | Notebook | Needs first | Machine | Rough time | Creates dataset |
| --- | --- | --- | --- | --- | --- |
| 1 | `01_prepare_dermoscopy` | `tpv-code`, `tpv-public-key` | CPU | 1-3 h | `tpv-derm-data` |
| 2 | `02_prepare_histopathology` | `tpv-code`, `tpv-public-key` | CPU | 1-2 h | `tpv-histo-data` |
| 3 | `00_gpu_timing_pilot` | step 1 and step 2 datasets | GPU T4 x2 | 1-3 h | none yet |
| 4 | `03_pilot_real_runs` | step 1 and step 2 datasets | GPU T4 x2 | 1-3 h | none |

Steps 1 and 2 are independent and may run at the same time. Steps 3 and 4 are independent of each other
but both need the datasets from steps 1 and 2. The times are rough guesses; measuring them is the purpose
of the pilot. Do **not** run notebooks 04-07 until the pilot has been reviewed and you have approved full
training in writing.

Kaggle changes its menus from time to time; if a button name differs slightly, look for the closest one.

---

## Part A. One-time setup

### A1. Kaggle account
1. Sign in at kaggle.com. Open your profile picture -> **Settings**.
2. Under **Phone verification**, verify your phone number. Without it, GPUs and Internet stay disabled in
   notebooks.
3. The same page shows your weekly GPU quota and how much is used.

### A2. Your own computer: Python and the key pair
1. Unzip `tpv-stage6-v1.2.zip`. Check the zip first if you like: its SHA-256 is given with the delivery
   (Windows: `certutil -hashfile tpv-stage6-v1.2.zip SHA256`; macOS/Linux: `shasum -a 256 tpv-stage6-v1.2.zip`).
2. Install Python 3.11-3.13 from python.org if you do not have it. In a terminal, inside the unzipped folder
   `tpv-stage6`:
   ```
   pip install -r requirements-local.txt
   python scripts/make_keys.py --out ../my_tpv_keys
   ```
3. Choose a passphrase of at least 12 characters and store it in a password manager.
4. `my_tpv_keys` now holds `public_key.pem` and `private_key.pem`.
   - `public_key.pem` goes to Kaggle (next step). It can lock labels, not unlock them.
   - `private_key.pem` stays on your computer, with one backup copy (e.g. an encrypted USB stick). It is
     needed only at the very end, for unsealing, which is designed to run on your own computer. Never upload it,
     paste it into a cell, or e-mail it.
   - If the private key or passphrase is lost, the external labels cannot be decrypted and data preparation
     must be repeated with a new key.

### A3. Upload two private datasets
For each: kaggle.com -> **Create** (the "+" button, left) -> **New Dataset**.

| Dataset title (type exactly) | What to upload | Visibility |
| --- | --- | --- |
| `tpv-code` | the file `tpv-stage6-v1.2.zip`, as it is (do not unzip) | **Private** |
| `tpv-public-key` | the file `public_key.pem` only | **Private** |

Click **Create**. Kaggle may unpack the zip or keep it zipped; the notebooks handle both.

*Updating the code later* (e.g. from v1.1): open the `tpv-code` dataset -> **New Version** -> upload the new
zip. In each notebook, check under **Input** that the newest version is attached. The first cell of every
notebook prints `code tree <16 characters>`; for v1.2 it must print the value given in `CHECKSUMS.md`
(section "code tree"). Send me that line with your outputs.

### A4. Import the notebooks
For each notebook in `tpv-stage6/notebooks/` you are about to run: kaggle.com -> **Create** ->
**New Notebook** -> menu **File** -> **Import Notebook** -> choose the `.ipynb` file. Rename it to the file name.

### A5. Settings for each notebook
In the notebook editor, open the right-hand panel (**Settings** / **Session options**):

| Setting | GPU notebooks (00, 03) | CPU notebooks (01, 02) |
| --- | --- | --- |
| Accelerator | **GPU T4 x2** | **None** (saves GPU quota) |
| Internet | **On** | **On** |
| Persistence | not needed | not needed |

Attach datasets with **Add Input** (or "+ Add Data") -> **Your Datasets** -> "+" next to each dataset named
in the notebook's first text cell. Packages are installed automatically by the first code cell (it needs
Internet on; it checks that `timm` is exactly 1.0.32).

### A6. Running a notebook in the background
1. Click **Save Version** (top right) -> **Save & Run All (Commit)** -> **Save**.
2. Kaggle runs the whole notebook on a fresh machine. You may close the browser.
3. **Stop the interactive editing session** (power icon / "Stop session"): an open session uses GPU quota
   even when idle.
4. Follow progress on the notebook page -> **Versions**, or the viewer -> **Logs**.

### A7. Saving outputs and downloading reports
After a successful version, open it (notebook page -> **Output** tab).
- **Download** one file: click it -> download icon. Everything: "Download All" / "Download output" (zip).
- **Make a dataset** from the output (after 01 and 02): Output section -> **New Dataset** (or "Create
  Dataset"), title as named in the notebook's last cell, **Private**, create. Wait until it is ready.

### A8. Checkpoints and interrupted sessions
- Only `/kaggle/working` of a version that **finished** is kept; anything else is lost when the session ends.
- Pilot notebooks are short: if one is interrupted, save a new version; it starts again from the beginning.
- In the later training phase (04): each model run writes its own folder, including `checkpoint_fp16.pt`, and
  `DONE` only when complete; a run is started only if its pilot-measured time fits in the session; after a
  session you turn the output into a dataset `tpv-runs-<modality>-<n>` and attach it to the next session,
  which skips every finished run and restarts unfinished ones from the beginning.

---

## Part B. Pilot instructions

### Step 1: `01_prepare_dermoscopy.ipynb`
- Attach `tpv-code`, `tpv-public-key`. CPU, Internet on. Save & Run All.
- Downloads HAM10000 (Harvard Dataverse), BCN20000 (ISIC Archive) and PAD-UFES-20 (Mendeley Data), checks
  checksums, stores 256 px images, groups near-duplicate lesions, splits HAM10000 by lesion group, removes
  external images that duplicate source images, encrypts all external labels on arrival, and reports
  identifiers (lesions, patients, missing images, PAD-UFES-20 file matching).
- Success: `DERMOSCOPY PREPARATION OK` and `"ok": true`.
- A deduplication warning is not a failure: send it with the pair images shown.
- Then: dataset **`tpv-derm-data`** (private, ~6 GB). Keep this notebook private (it shows images).
- **Send me:** `data_derm/prep_report.json` and the printed output of the check cell.

### Step 2: `02_prepare_histopathology.ipynb`
- Attach `tpv-code`, `tpv-public-key`. CPU, Internet on. Save & Run All.
- Downloads the pinned Camelyon17-WILDS copy (~10.7 GB), stops if the official split sizes differ, builds a
  patient-disjoint ID test set, checks hospital and patient separation, samples the external hospitals
  without labels, encrypts external labels.
- Success: `HISTOPATHOLOGY PREPARATION OK` and `"ok": true`.
- Then: dataset **`tpv-histo-data`** (private, ~2 GB).
- **Send me:** `data_histo/prep_report.json` and the printed check.

### Step 3: `00_gpu_timing_pilot.ipynb`
- Attach `tpv-code`, `tpv-derm-data`, `tpv-histo-data`. GPU T4 x2, Internet on. Save & Run All.
- Leave `BUDGET_GPU_HOURS = 110` unless your realistic budget differs (two T4s for one hour = 2 GPU-hours).
- Measures every architecture's training, inference and explanation cost and applies the pre-specified
  design rule.
- Success: `TIMING PILOT OK`, a table of 16 architectures x 2 modalities and the design options.
- **Send me:** `pilot/pilot_timing.json`, `pilot/pilot_per_arch.csv`, `pilot/design.json`. No dataset yet.

### Step 4: `03_pilot_real_runs.ipynb`
- Attach `tpv-code`, `tpv-derm-data`, `tpv-histo-data`. GPU T4 x2, Internet on. Save & Run All.
- Runs ResNet-18 (3 epochs dermoscopy, 2 epochs histopathology) and ViT-S (1 epoch) through the full
  pipeline, reloads the checkpoints, confirms external prediction files hold no labels, then repeats the
  dermoscopy ResNet-18 run to measure reproducibility. These shortened runs can never enter the study.
- Success: `PILOT OK`, `external prediction files contain no labels`, `DATA STILL LABEL-FREE`, and
  `REPRODUCIBLE` (or two numbers to send me).
- **Send me:** `pilot_summary.csv`, `determinism.json`, every `pilot_runs/*/result.json` and
  `pilot_runs/*/train_log.csv` (easiest: the output zip without the `.pt` checkpoints), and the notebook log
  if anything printed a warning.

---

## Expected output files (pilot)

| After | File | What it tells us |
| --- | --- | --- |
| 01 | `data_derm/prep_report.json` | counts per split and class, identifiers, duplicates removed, external image counts, per-image licences, checksums, seal records (no labels) |
| 02 | `data_histo/prep_report.json` | patches per hospital, ID-test patients, patients and slides per split, hospital/patient separation, external counts, seal records |
| 00 | `pilot/pilot_timing.json`, `pilot/pilot_per_arch.csv`, `pilot/design.json` | measured throughput and explanation cost per architecture; projected GPU-hours per design option; design chosen by the rule (provisional) |
| 03 | `pilot_summary.csv`, `pilot_runs/*/result.json`, `pilot_runs/*/train_log.csv` | minutes per step, GPU memory, epochs and validation AUROC per epoch (convergence), ID metrics and proxies after short training, checkpoint size |
| 03 | `determinism.json` | largest logit difference between two identical runs (validation and test) and largest proxy difference |

None of these files contains an external label.

## Troubleshooting

| You see | Meaning | What to do |
| --- | --- | --- |
| Version marked **Successful**, last cell prints its OK line | Finished correctly | Download the listed files |
| Version marked **Error** / **Failed** | A cell stopped | Open **Logs**, copy the last ~40 lines, send them to me |
| `command failed (...)` | A study check refused or a step crashed | Send me the log; do not edit the code |
| `missing packages ... turn Internet on` or `timm ... is not 1.0.32` | Internet was off | Turn Internet on, save a new version |
| `attach exactly one ...` / `expected one ... found []` | A dataset missing or attached twice | Fix the inputs, save a new version |
| `attach tpv-derm-data and tpv-histo-data` (notebook 00) | Steps 1-2 not finished or not attached | Finish them, attach both datasets |
| `N BCN20000 images failed to download` | ISIC download failed after 4 retries per image | Save a new version later (it restarts from scratch) |
| `only N PAD-UFES-20 images matched` / HAM10000 count message | A source file changed or a download broke | Stop and send me the log; do not work around it |
| `... does not match` (checksum) or split-size message (02) | The source data differ from the verified version | Stop and send me the log |
| `lesion-group leakage`, `patient leakage`, `a patient appears in two hospitals` | A split-integrity assertion failed | Stop and send me the log |
| CUDA out of memory | An architecture needs a smaller batch | Send me the log (it is a design question) |
| Session stops near 12 hours | Kaggle's limit | Should not happen in the pilot; tell me |
| GPU quota used up | Weekly limit reached | Wait for the weekly reset (shown in Settings) |

## Part C. After the pilot (not now)

After I have checked the pilot against `docs/PILOT_APPROVAL_CRITERIA.md` and you have approved full training,
the sequence is: 04 (repeated sessions per modality) -> 05 freeze -> private timestamp on your computer ->
unseal on your computer (`docs/LOCK_CHECKLIST.md`, section D) -> 07 analysis and figures.
