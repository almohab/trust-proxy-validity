"""Private RFC 3161 timestamp of the freeze digest (approved decision P3). Run on YOUR computer.

What leaves your computer: only the SHA-256 hash of FREEZE_DIGEST.txt (64 hexadecimal characters), sent to
the timestamp authority (TSA). The digest itself is a hash of the freeze manifest, so nothing about the data,
models, results or manuscript is sent or published.

Setup once:   pip install rfc3161ng
Use:          python timestamp_freeze.py path/to/FREEZE_DIGEST.txt

Default TSA: FreeTSA (https://freetsa.org/tsr; its signing certificate https://freetsa.org/files/tsa.crt is
downloaded too). Another RFC 3161 service can be used with --tsa URL --tsa-cert FILE.

Writes next to the digest file:
  FREEZE_DIGEST.tsr          the signed timestamp token
  tsa.crt                    the TSA signing certificate used to verify it
  TIMESTAMP_RECEIPT.json     time, digest hash, TSA, file hashes
Upload FREEZE_DIGEST.tsr and tsa.crt (nothing else) as the private Kaggle dataset `tpv-commitment`, or keep them
for the local unseal (docs/LOCK_CHECKLIST.md).

Independent check (optional, needs OpenSSL and FreeTSA's root cacert.pem):
  openssl ts -verify -in FREEZE_DIGEST.tsr -data FREEZE_DIGEST.txt -CAfile cacert.pem -untrusted tsa.crt
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("digest_file")
    ap.add_argument("--tsa", default="https://freetsa.org/tsr", help="RFC 3161 service URL")
    ap.add_argument("--tsa-cert", default=None, help="TSA signing certificate (PEM or DER); default: FreeTSA's, downloaded")
    ap.add_argument("--cert-url", default="https://freetsa.org/files/tsa.crt")
    a = ap.parse_args()
    try:
        import rfc3161ng
        from pyasn1.codec.der import encoder
    except ImportError:
        sys.exit("please run:  pip install rfc3161ng")

    f = Path(a.digest_file)
    data = f.read_bytes()
    out_dir = f.parent
    cert_path = Path(a.tsa_cert) if a.tsa_cert else out_dir / "tsa.crt"
    if not a.tsa_cert:
        with urllib.request.urlopen(a.cert_url, timeout=60) as r:
            cert_path.write_bytes(r.read())
    cert = cert_path.read_bytes()

    ts = rfc3161ng.RemoteTimestamper(a.tsa, certificate=cert, hashname="sha256", include_tsa_certificate=True)
    tsr = ts(data=data, return_tsr=True)            # sends sha256(data) only; verifies the reply
    token = encoder.encode(tsr)
    (out_dir / "FREEZE_DIGEST.tsr").write_bytes(token)

    tst = tsr.time_stamp_token
    assert rfc3161ng.check_timestamp(tst, certificate=cert, data=data, hashname="sha256")
    when = rfc3161ng.get_timestamp(tst)
    receipt = {
        "timestamp_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "digest_file": f.name,
        "digest_file_sha256_sent_to_tsa": hashlib.sha256(data).hexdigest(),
        "freeze_digest": data.decode().strip(),
        "tsa_url": a.tsa,
        "tsa_cert_sha256": hashlib.sha256(cert).hexdigest(),
        "token_sha256": hashlib.sha256(token).hexdigest(),
    }
    (out_dir / "TIMESTAMP_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
    print(f"\nVerified. Token written to {out_dir / 'FREEZE_DIGEST.tsr'}")


if __name__ == "__main__":
    main()
