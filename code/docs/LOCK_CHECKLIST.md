# External-label lock: checklist (v1.2, approved decision P3)

Tick block A before data preparation, B during the study, C at the freeze, D at unsealing. Keep the
completed checklist; it goes into the supplementary material.

## What the lock is, and what it is not

All external datasets are public. Anyone, including the investigators, could download their labels
elsewhere at any time, so the study **cannot claim blinded external evaluation**. The lock is an
**auditable procedural lock**:

1. External labels (and the BCN20000 / PAD-UFES-20 confirmation fields used by P6) are separated from the
   images on download and encrypted (RSA-3072 OAEP + Fernet) with a public key. The private key and its
   passphrase stay offline on the investigator's computer.
2. Every label-free output (predictions, trust proxies, configuration, analysis plan) and a byte-exact
   snapshot of the code are hashed into a freeze manifest before any label is decrypted.
3. The freeze digest is timestamped privately with RFC 3161 (only a hash leaves the investigator's
   computer; nothing is published).
4. The decryption code refuses to run unless every frozen file, the code snapshot, the current code and the
   configuration still match the manifest, and the timestamp token certifies exactly this digest with a valid
   signature. It logs what it checked, including the timestamp time.

This makes post-hoc changes **detectable**, not impossible. The manuscript describes it in exactly these
terms. Verified in the synthetic test: refusal without a timestamp, with a timestamp of another digest,
with another authority's certificate, after a changed frozen file, after a changed configuration, with a
modified code snapshot, with a wrong passphrase, for a synthetic-test freeze, and for direct label access.

## A. Before data preparation

- [ ] Key pair generated on my own computer: `python scripts/make_keys.py --out my_tpv_keys`.
- [ ] Only `public_key.pem` uploaded to Kaggle (private dataset `tpv-public-key`).
- [ ] `private_key.pem` and the passphrase stored offline (password manager + one encrypted backup); never
      pasted into a notebook, a dataset or a message.
- [ ] `configs/label_mapping.yaml` and `configs/analysis_plan.yaml` (v1.2) read and accepted.

## B. During preparation and training

- [ ] `tpv.check data` printed `"ok": true` for both modalities.
- [ ] Raw downloads removed from scratch after preparation (BCN20000 and PAD-UFES-20 metadata carry labels).
- [ ] I did not open BCN20000, PAD-UFES-20 or Camelyon17 external labels anywhere (ISIC website, Mendeley CSV,
      WILDS metadata) during the study.
- [ ] No setting was changed after seeing any external output; design changes after the pilot approved in
      writing, with date and reason.

## C. Freeze (notebook 05) and private timestamp (your computer)

- [ ] All design runs done for both modalities (`tpv.check runs`), or missing runs listed as deviations.
- [ ] `tpv-code` is final; no further edits.
- [ ] Notebook 05 finished; private dataset `tpv-freeze` created; `FREEZE_DIGEST.txt` downloaded.
- [ ] On my computer: `pip install -r requirements-local.txt`, then
      `python scripts/timestamp_freeze.py FREEZE_DIGEST.txt` -> `FREEZE_DIGEST.tsr`, `tsa.crt`,
      `TIMESTAMP_RECEIPT.json` (default authority: FreeTSA; only the SHA-256 of the digest file is sent).
- [ ] Timestamp time (UTC) from the receipt: ______________________
- [ ] Freeze date (UTC): ______________________

## D. Unseal (recommended on your own computer, so the private key never leaves it)

1. Download the `tpv-freeze` dataset (Kaggle: dataset page -> Download) and unzip it, e.g. to `tpv-freeze/`.
2. In a terminal, inside the unzipped `tpv-stage6` package folder (the same v1.2 code as at the freeze):
   ```
   # Windows (Command Prompt):  set PYTHONPATH=src
   # macOS / Linux:             export PYTHONPATH=src
   python -m tpv.unseal --freeze path/to/tpv-freeze --out unsealed --commitment-file path/to/FREEZE_DIGEST.tsr --tsa-cert path/to/tsa.crt --private-key path/to/my_tpv_keys/private_key.pem
   ```
   The passphrase is asked for on screen and is not stored. The run prints `timestamp verified: <time> UTC`.
3. Upload the `unsealed/` folder as the private Kaggle dataset `tpv-unsealed` (for notebook 07), or run
   notebook 07's two commands locally.

- [ ] The gate printed `timestamp verified` and `unsealed: ...` (no refusal).
- [ ] `UNSEAL_LOG.json` saved: digest, timestamp (time, token and certificate hashes), unseal time, counts per
      site and task, including the P6 subset counts.
- [ ] Alternative used instead (only if you accepted it): notebook 06 with Kaggle Secrets, deleted afterwards.

## E. After unsealing

- [ ] Analysis run exactly as `configs/analysis_plan.yaml` specifies (notebook 07, unchanged code).
- [ ] Any additional analysis labelled exploratory in the manuscript.
- [ ] Every deviation (failed runs, changed design, re-freeze) listed in the methods.
