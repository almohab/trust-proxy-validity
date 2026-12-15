#!/usr/bin/env bash
# End-to-end test on synthetic data (CPU, ~10 min). Never produces study results: every number it prints
# comes from synthetic images and randomly initialised models.
# Usage: bash tests/run_synthetic_test.sh            (needs the `openssl` command for the test timestamp)
set -euo pipefail
cd "$(dirname "$0")/.."
export TPV_CONFIG_DIR=tests/configs PYTHONPATH=src TPV_TEST_MODE=1 TPV_CACHE=tests_out/cache
export TPV_PRIVATE_KEY_FILE=tests_out/keys/private_key.pem
O=tests_out
rm -rf "$O"
expect_fail () { if "$@" >/tmp/tpv_expect.log 2>&1; then echo "FAIL: expected refusal: $*"; exit 1; else echo "  refused as expected: $(grep -v '^\s*$' /tmp/tpv_expect.log | tail -1)"; fi; }
PW=synthetic-test-passphrase

echo "== 0 unit checks"
python tests/test_trax_fidelity.py
python tests/test_pad_matching.py
python tests/test_corruptions.py
python tests/test_captum_crosscheck.py      # skipped if Captum is not installed
python tests/test_xai_split.py              # v1.3 primary-only explanation path
echo "== 1 synthetic raw data + real preparation code"
python tests/make_synthetic.py --out $O
python -m tpv.check data $O/data_derm > /dev/null && python -m tpv.check data $O/data_histo > /dev/null && echo "  data checks passed"
echo "== 2 timing pilot and design rule"
python -m tpv.pilot --out $O/pilot --derm-data $O/data_derm --histo-data $O/data_histo --iters 2 --budget-hours 5 >/dev/null
echo "== 3 all runs (no pretrained weights offline)"
for m in derm histo; do
  python -m tpv.run --modality $m --data $O/data_$m --out $O/runs_$m --runs design --design $O/pilot/design.json --no-pretrained --workers 0 >/dev/null 2>&1
  n=$(ls $O/runs_$m/*/DONE | wc -l); echo "  $m runs done: $n"; ! ls $O/runs_$m/*/ERROR* 2>/dev/null
  python -m tpv.check runs $O/runs_$m --design $O/pilot/design.json --modality $m | python -c "import json,sys; d=json.load(sys.stdin); assert d['done']==d['wanted'] and not d['failed'], d; print('  run check:', d['done'], 'of', d['wanted'])"
done
echo "== 4 freeze, then a private RFC 3161 timestamp from a local test authority"
python -m tpv.freeze --runs derm=$O/runs_derm --runs histo=$O/runs_histo --data derm=$O/data_derm --data histo=$O/data_histo --design $O/pilot/design.json --out $O/freeze | tail -1
mkdir -p $O/commitment && cp $O/freeze/FREEZE_DIGEST.txt $O/commitment/
python tests/local_tsa.py stamp $O/commitment/FREEZE_DIGEST.txt
TS="--commitment-file $O/commitment/FREEZE_DIGEST.tsr --tsa-cert $O/commitment/tsa.crt"
echo "== 5 gate refusals (each must refuse to decrypt)"
expect_fail python -m tpv.freeze --runs derm=$O/runs_derm --data derm=$O/data_derm --out $O/freeze
TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x
cp $O/freeze/derm/proxies_table.csv /tmp/tpv_bak.csv; echo "tampered" >> $O/freeze/derm/proxies_table.csv
TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x $TS
cp /tmp/tpv_bak.csv $O/freeze/derm/proxies_table.csv
echo "# tamper" >> tests/configs/label_mapping.yaml
TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x $TS
sed -i '$ d' tests/configs/label_mapping.yaml
TPV_KEY_PASSPHRASE=wrong-passphrase expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x $TS
expect_fail python -c "from tpv.data.seal import load_external_labels as f; f('$O/freeze/derm/data/sealed/ext_bcn20000.sealed.json', b'', '', _gate_token=None)"
TPV_TEST_MODE=0 TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x $TS
# a timestamp of a different digest, and a token checked against another authority's certificate
mkdir -p $O/wrong && echo "0000" > $O/wrong/FREEZE_DIGEST.txt && python tests/local_tsa.py stamp $O/wrong/FREEZE_DIGEST.txt >/dev/null
TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x --commitment-file $O/wrong/FREEZE_DIGEST.tsr --tsa-cert $O/wrong/tsa.crt
TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x --commitment-file $O/commitment/FREEZE_DIGEST.tsr --tsa-cert $O/wrong/tsa.crt
# the frozen code snapshot must match the frozen code hashes
cp $O/freeze/code_snapshot.zip /tmp/tpv_snap.zip; python - <<'PY'
import zipfile; z = zipfile.ZipFile("tests_out/freeze/code_snapshot.zip", "a"); z.writestr("extra.py", "x = 1\n"); z.close()
PY
TPV_KEY_PASSPHRASE=$PW expect_fail python -m tpv.unseal --freeze $O/freeze --out $O/u_x $TS
cp /tmp/tpv_snap.zip $O/freeze/code_snapshot.zip
test ! -e $O/u_x/outcomes_table.csv && echo "  no outcome file was written by any refused attempt"
echo "== 6 unseal with the verified timestamp"
TPV_KEY_PASSPHRASE=$PW python -m tpv.unseal --freeze $O/freeze --out $O/unsealed $TS --B 200 | tail -2
python - <<'PY'
import json; log = json.load(open("tests_out/unsealed/UNSEAL_LOG.json"))
assert log["timestamp"]["ok"] and log["timestamp"]["time_utc"], "timestamp not verified"
hc = {k: v for k, v in log["sites"].items() if k.endswith("primary_histoconfirmed")}
assert hc and all("n_not_confirmed" in v and "estimable" in v for v in hc.values()), hc
print("  timestamp verified and logged:", log["timestamp"]["time_utc"])
print("  P6 subset:", {k.split("|")[1]: (v["n_scored"], v["n_pos"], v["n_neg"], "estimable" if v["estimable"] else "not estimable") for k, v in hc.items()})
PY
echo "== 7 statistics and figures"
python -m tpv.analysis.stats --freeze $O/freeze --unsealed $O/unsealed --out $O/results --B 200 --B-sensitivity 100 2>/dev/null | tail -1
python -m tpv.analysis.figures --freeze $O/freeze --unsealed $O/unsealed --results $O/results --out $O/figures 2>/dev/null | tail -1
python - <<'PY'
import pandas as pd, json
r = "tests_out/results"
ap = pd.read_csv(f"{r}/H2_H3_adjusted_predictiveness.csv")
d = ap[(ap.modality == "derm") & (ap.proxy == "trax_screening") & (ap.kind == "AP")].set_index("site")["estimate"]
assert abs(d["pooled"] - d["bcn20000"]) < 1e-12, "P2: dermoscopy primary estimate must equal BCN20000 alone"
assert "pooled_all_sites" in d.index, "P2: S3b (BCN + PAD) missing"
p5 = pd.read_csv(f"{r}/P5_corruption_sensitivity.csv")
assert {"corruption_retained_illumination", "corruption_retained_white_balance", "corruption_retained_auroc_nonaug"} <= set(p5.proxy)
assert p5["p_holm_within_P5"].notna().any()
s = pd.read_csv(f"{r}/sensitivity_analyses.csv")
assert s["stat"].str.startswith("trax_v1style_screening").any(), "S14 missing"
hc = json.load(open(f"{r}/secondary_histoconfirmed/summary.json"))
mv = pd.read_csv("tests_out/freeze/derm/multiverse_table.csv")
print("  P2 primary-site rule, S3b, P5 (Holm), S14, P6 outputs present; multiverse specs:", mv.shape[1] - 1)
PY
echo "ALL CHECKS PASSED"
