"""Sealing of external labels.

External-site labels are encrypted at download time with a PUBLIC key. The
matching PRIVATE key is generated on the researcher's own computer
(scripts/make_keys.py) and is never uploaded until the unseal step. Labels are
never written to disk in plain text before unsealing.

Honest limitation: these datasets are public, so a determined person could
download the labels elsewhere. The seal is a procedural, auditable lock: the
code cannot read labels until a freeze manifest exists and verifies, and the
manifest digest is posted publicly (timestamped) before unsealing.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pandas as pd

from ..utils import sha256_bytes, write_json, read_json


def _crypto():
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    return Fernet, hashes, serialization, padding, rsa


def generate_keypair(private_path: str | Path, public_path: str | Path, passphrase: str) -> None:
    Fernet, hashes, serialization, padding, rsa = _crypto()
    if len(passphrase) < 12:
        raise ValueError("use a passphrase of at least 12 characters")
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    priv = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.BestAvailableEncryption(passphrase.encode()),
    )
    pub = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    Path(private_path).write_bytes(priv)
    Path(public_path).write_bytes(pub)


def canonical_label_bytes(df: pd.DataFrame, key: str) -> bytes:
    """Deterministic CSV serialisation used for the integrity hash."""
    d = df.sort_values(key).reset_index(drop=True)
    buf = io.StringIO()
    d.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def seal_labels(df: pd.DataFrame, key: str, site: str, public_key_pem: bytes, out_path: str | Path) -> dict:
    """Encrypt a label table. Returns the public part of the seal record."""
    Fernet, hashes, serialization, padding, rsa = _crypto()
    plaintext = canonical_label_bytes(df, key)
    pub = serialization.load_pem_public_key(public_key_pem)
    fkey = Fernet.generate_key()
    token = Fernet(fkey).encrypt(plaintext)
    enc_key = pub.encrypt(fkey, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    record = {
        "site": site,
        "key_column": key,
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "plaintext_sha256": sha256_bytes(plaintext),
        "public_key_sha256": sha256_bytes(public_key_pem),
        "enc_key_b64": base64.b64encode(enc_key).decode(),
        "token_b64": base64.b64encode(token).decode(),
    }
    write_json(record, out_path)
    return {k: v for k, v in record.items() if not k.endswith("_b64")}


def _unseal_record(record: dict, private_key_pem: bytes, passphrase: str) -> pd.DataFrame:
    Fernet, hashes, serialization, padding, rsa = _crypto()
    priv = serialization.load_pem_private_key(private_key_pem, password=passphrase.encode())
    fkey = priv.decrypt(base64.b64decode(record["enc_key_b64"]),
                        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    plaintext = Fernet(fkey).decrypt(base64.b64decode(record["token_b64"]))
    if sha256_bytes(plaintext) != record["plaintext_sha256"]:
        raise RuntimeError(f"integrity check failed for sealed labels of {record['site']}")
    return pd.read_csv(io.BytesIO(plaintext))


def load_external_labels(sealed_path: str | Path, private_key_pem: bytes, passphrase: str, *, _gate_token: object) -> pd.DataFrame:
    """Decrypt labels. Only callable with the token issued by tpv.unseal after the
    freeze manifest has been verified (see tpv.unseal.UnsealGate)."""
    # duck-typed so that the gate works whether tpv.unseal runs as a module or as __main__
    if type(_gate_token).__name__ != "UnsealGate" or getattr(_gate_token, "verified", False) is not True \
            or not getattr(_gate_token, "digest", None):
        raise PermissionError("external labels are locked: run the freeze step and verify the manifest first")
    return _unseal_record(read_json(sealed_path), private_key_pem, passphrase)
