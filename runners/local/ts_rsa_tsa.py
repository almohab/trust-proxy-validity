"""Private RFC 3161 timestamp of FREEZE_DIGEST.txt from a TSA that signs with RSA.

Why: the package's verifier (rfc3161ng 2.1.3, used by scripts/timestamp_freeze.py and by the frozen
unseal gate) checks only RSA signatures, and FreeTSA's token is signed with an elliptic-curve key, so it
cannot be verified. This helper asks an RSA-signing public TSA instead. Only the SHA-256 hash of the
digest file is sent. It writes the same three files as timestamp_freeze.py:
FREEZE_DIGEST.tsr (the TSA response), tsa.crt (the signer certificate taken from the token, DER) and
TIMESTAMP_RECEIPT.json, and checks the token with rfc3161ng exactly as the unseal gate will.
"""
import hashlib, json, sys, urllib.request
from pathlib import Path

import rfc3161ng
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import rsa
from pyasn1.codec.der import decoder, encoder

TSAS = ["http://timestamp.digicert.com",
        "http://timestamp.sectigo.com",
        "http://timestamp.globalsign.com/tsa/r6advanced1"]


def main():
    f = Path(sys.argv[1])
    data = f.read_bytes()
    out = f.parent
    digest = hashlib.sha256(data).digest()
    req = rfc3161ng.make_timestamp_request(digest=digest, hashname="sha256", include_tsa_certificate=True)
    body = encoder.encode(req)
    errors = []
    for url in TSAS:
        try:
            r = urllib.request.Request(url, data=body, headers={"Content-Type": "application/timestamp-query"})
            raw = urllib.request.urlopen(r, timeout=60).read()
            resp, _ = decoder.decode(raw, asn1Spec=rfc3161ng.TimeStampResp())
            status = int(resp["status"]["status"])
            if status not in (0, 1):
                raise ValueError(f"TSA status {status}")
            tst = resp.time_stamp_token
            signer = None
            for c in tst.content["certificates"]:
                der = encoder.encode(c[0])
                try:
                    cert = x509.load_der_x509_certificate(der)
                    if not isinstance(cert.public_key(), rsa.RSAPublicKey):
                        continue
                    if rfc3161ng.check_timestamp(tst, certificate=der, data=data, hashname="sha256"):
                        signer = (der, cert)
                        break
                except Exception:
                    continue
            if signer is None:
                raise ValueError("no RSA signer certificate in the token verifies it")
            der, cert = signer
            (out / "FREEZE_DIGEST.tsr").write_bytes(raw)
            (out / "tsa.crt").write_bytes(der)
            # the same check the unseal gate makes, from the files just written
            resp2, _ = decoder.decode((out / "FREEZE_DIGEST.tsr").read_bytes(), asn1Spec=rfc3161ng.TimeStampResp())
            assert rfc3161ng.check_timestamp(resp2.time_stamp_token, certificate=(out / "tsa.crt").read_bytes(),
                                             data=data, hashname="sha256")
            when = rfc3161ng.get_timestamp(resp2.time_stamp_token)
            receipt = {
                "timestamp_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "digest_file": f.name,
                "digest_file_sha256_sent_to_tsa": hashlib.sha256(data).hexdigest(),
                "freeze_digest": data.decode().strip(),
                "tsa_url": url,
                "tsa_signer_subject": cert.subject.rfc4514_string(),
                "tsa_signer_issuer": cert.issuer.rfc4514_string(),
                "tsa_cert_sha256": hashlib.sha256(der).hexdigest(),
                "token_sha256": hashlib.sha256(raw).hexdigest(),
                "earlier_attempt": "FreeTSA token could not be verified (EC signature; verifier supports RSA only)",
            }
            (out / "TIMESTAMP_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
            print(json.dumps(receipt, indent=2))
            print("\nVerified. Token written to", out / "FREEZE_DIGEST.tsr")
            return
        except Exception as e:
            errors.append(f"{url}: {type(e).__name__}: {e}")
            print("could not use", url, "-", errors[-1])
    sys.exit("no TSA gave a verifiable token:\n  " + "\n  ".join(errors))


if __name__ == "__main__":
    main()
