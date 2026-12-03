"""Build the LMCache 0.3.7 wheel with request IDs in its retrieval log.

The replay's analysis attributes each CPU-to-GPU restore to a request through the
request_id that lmcache-replay-request-id.patch adds to LMCache's retrieval log
line. This downloads the official cp311 wheel, verifies it, applies the patch,
and repacks it with a regenerated RECORD. Pass the result to serve.sh through
CONTINUUM_LMCACHE_WHEEL.

"""

import argparse
import base64
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile

URL = ("https://files.pythonhosted.org/packages/fe/44/2a65d410795e9cef37ddfc4cce4808b4e8eefa7467a6435a524313411e79/"
       "lmcache-0.3.7-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl")
SHA256 = "0f4ab40aaee9bb59f74583ef791dbcee2df8779904dbf140929f37eb455a5a11"
PATCH = Path(__file__).resolve().with_name("lmcache-replay-request-id.patch")
MARKER = "request_id=%s"


def record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the request-ID-logging LMCache wheel.")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = URL.rsplit("/", 1)[1]
    output = args.output_dir / name
    temporary = output.with_suffix(".tmp")
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        original = scratch / name
        with urlopen(URL, timeout=120) as response:
            original.write_bytes(response.read())
        if sha256(original.read_bytes()).hexdigest() != SHA256:
            raise SystemExit("the downloaded LMCache wheel does not match its published checksum")
        tree = scratch / "tree"
        with zipfile.ZipFile(original) as wheel:
            wheel.extractall(tree)
            order = wheel.namelist()
        subprocess.run(["patch", "-p1", "--forward", "-d", str(tree), "-i", str(PATCH)], check=True)
        if MARKER not in (tree / "lmcache/v1/cache_engine.py").read_text():
            raise SystemExit("the request-ID patch did not apply")
        record = next(path for path in order if path.endswith(".dist-info/RECORD"))
        lines = []
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as wheel:
            for path in order:
                if path == record or path.endswith("/"):
                    continue
                data = (tree / path).read_bytes()
                info = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
                info.external_attr = ((tree / path).stat().st_mode & 0xFFFF) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                wheel.writestr(info, data)
                lines.append(f"{path},{record_hash(data)},{len(data)}")
            lines.append(f"{record},,")
            wheel.writestr(record, "\n".join(lines) + "\n")
    temporary.replace(output)
    print(f"{output} sha256={sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
