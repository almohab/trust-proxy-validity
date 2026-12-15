"""A throw-away RFC 3161 timestamp authority for the synthetic tests (needs the `openssl` command).

  python tests/local_tsa.py stamp path/to/FREEZE_DIGEST.txt

creates a self-signed TSA certificate in a temporary folder, serves it on 127.0.0.1, and runs
scripts/timestamp_freeze.py against it, so the same code path as with FreeTSA is exercised. The token is
valid only for tests: its certificate is not trusted by anyone.
"""
from __future__ import annotations

import http.server
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

CNF = """[ req ]
distinguished_name = dn
prompt = no
[ dn ]
CN = Synthetic test TSA (not trusted)
[ v3_tsa ]
basicConstraints = CA:FALSE
keyUsage = critical, digitalSignature, nonRepudiation
extendedKeyUsage = critical, timeStamping
[ tsa ]
default_tsa = tsa1
[ tsa1 ]
dir = {d}
serial = {d}/serial
crypto_device = builtin
signer_cert = {d}/tsa.crt
signer_key = {d}/tsa.key
signer_digest = sha256
default_policy = 1.2.3.4.1
other_policies = 1.2.3.4.5
digests = sha256
accuracy = secs:1
ordering = no
tsa_name = no
ess_cert_id_chain = no
ess_cert_id_alg = sha256
"""


def make_tsa(d: Path) -> Path:
    (d / "tsa.cnf").write_text(CNF.format(d=d))
    (d / "serial").write_text("01\n")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(d / "tsa.key"),
                    "-out", str(d / "tsa.crt"), "-days", "30", "-config", str(d / "tsa.cnf"), "-extensions", "v3_tsa"],
                   check=True, capture_output=True)
    return d / "tsa.crt"


def serve(d: Path) -> tuple[http.server.HTTPServer, str]:
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            q = self.rfile.read(int(self.headers["Content-Length"]))
            (d / "q.tsq").write_bytes(q)
            subprocess.run(["openssl", "ts", "-reply", "-queryfile", str(d / "q.tsq"), "-config", str(d / "tsa.cnf"),
                            "-section", "tsa1", "-out", str(d / "r.tsr")], check=True, capture_output=True)
            body = (d / "r.tsr").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/timestamp-reply")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/tsr"


def stamp(digest_file: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        cert = make_tsa(d)
        srv, url = serve(d)
        try:
            subprocess.run([sys.executable, str(root / "scripts/timestamp_freeze.py"), str(digest_file), "--tsa", url,
                            "--tsa-cert", str(cert)], check=True, capture_output=True)
            (digest_file.parent / "tsa.crt").write_bytes(cert.read_bytes())
        finally:
            srv.shutdown()


if __name__ == "__main__":
    assert sys.argv[1] == "stamp"
    stamp(Path(sys.argv[2]))
    print("token:", Path(sys.argv[2]).parent / "FREEZE_DIGEST.tsr")
