"""Run this ON YOUR OWN COMPUTER (not on Kaggle), once, before data preparation.

  pip install cryptography
  python make_keys.py --out my_tpv_keys

Creates:
  public_key.pem   -> upload to a private Kaggle dataset named "tpv-public-key"
  private_key.pem  -> keep offline (passphrase-protected). Needed only at the unseal step.
Never paste the private key into a notebook cell or commit it anywhere.
"""
import argparse
import getpass
import hashlib
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
pw = getpass.getpass("Passphrase for the private key (>= 12 characters): ")
if len(pw) < 12 or pw != getpass.getpass("Repeat passphrase: "):
    raise SystemExit("passphrases differ or are too short")
key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
(out / "private_key.pem").write_bytes(key.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.BestAvailableEncryption(pw.encode())))
pub = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
(out / "public_key.pem").write_bytes(pub)
print("public key sha256:", hashlib.sha256(pub).hexdigest())
print("Upload ONLY public_key.pem to Kaggle. Store private_key.pem and the passphrase safely (e.g. password manager).")
