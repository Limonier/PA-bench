"""Download the two benchmarks into pgmem_eval/data/ with size + hash reporting.

Both sources are public. Nothing here needs a token.

  python fetch_data.py            # download what is missing
  python fetch_data.py --check    # verify only
  python fetch_data.py --mirror   # use hf-mirror.com for LongMemEval (CN networks)

Behind a TLS-intercepting proxy, set PGMEM_EVAL_INSECURE_TLS=1.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

LONGMEMEVAL = {
    "longmemeval_s_cleaned.json": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
        "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    ),
    "longmemeval_oracle.json": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
        "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
    ),
}

LOCOMO = {
    "locomo10.json": (
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
    ),
}

# Reference sizes; the manifest records the authoritative sha256 after download.
EXPECTED_MB = {
    "longmemeval_s_cleaned.json": 200,
    "longmemeval_oracle.json": 5,
    "locomo10.json": 10,
}


def _context():
    if os.environ.get("PGMEM_EVAL_INSECURE_TLS") == "1":
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    return ssl.create_default_context()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str, urls, mirror: bool, check_only: bool) -> bool:
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / name
    if target.exists():
        size = target.stat().st_size / 1e6
        print(f"[skip] {name} already present ({size:.1f} MB, sha256 {_sha256(target)[:16]}…)")
        return True
    if check_only:
        print(f"[miss] {name}")
        return False

    url = urls[1] if mirror else urls[0]
    print(f"[get ] {name} <- {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "pgmem_eval/1.0"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         urllib.request.HTTPSHandler(context=_context()))
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with opener.open(request, timeout=120) as response, partial.open("wb") as handle:
            total = 0
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
                total += len(block)
                if total % (50 << 20) < (1 << 20):
                    print(f"       {total / 1e6:.0f} MB", flush=True)
        partial.replace(target)
    except Exception as exc:
        if partial.exists():
            partial.unlink()
        print(f"[fail] {name}: {type(exc).__name__}: {exc}"[:300])
        print("       retry with --mirror, or set PGMEM_EVAL_INSECURE_TLS=1 behind a proxy")
        return False

    size = target.stat().st_size / 1e6
    expected = EXPECTED_MB.get(name)
    flag = "" if expected is None else ("  (size looks fine)" if size > expected * 0.5 else "  (SUSPICIOUSLY SMALL)")
    print(f"[ok  ] {name} {size:.1f} MB  sha256 {_sha256(target)}{flag}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify presence only")
    parser.add_argument("--mirror", action="store_true", help="use hf-mirror.com")
    parser.add_argument("--only", choices=("longmemeval", "locomo"), default=None)
    args = parser.parse_args()

    ok = True
    if args.only in (None, "longmemeval"):
        for name, urls in LONGMEMEVAL.items():
            ok &= fetch(name, urls, args.mirror, args.check)
    if args.only in (None, "locomo"):
        for name, urls in LOCOMO.items():
            ok &= fetch(name, urls, args.mirror, args.check)

    print()
    if ok:
        print("data ready; next: python manifest.py")
        return 0
    print("missing files above; see README 3 for manual download")
    return 1


if __name__ == "__main__":
    sys.exit(main())
