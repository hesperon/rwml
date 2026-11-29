"""The stored raw results as a release asset: every run of the benchmark protocols as Parquet, with manifests,
SCHEMA.md and the scaled series. Not kept in git.

    python -m rwml.bench.release                       where the asset is published and how to get it
    python -m rwml.bench.release --file <asset.tar.gz> [--dest DIR]   check its SHA-256 and unpack it
    python -m rwml.bench.release --download [--dest DIR]               download (once a URL is published), check, unpack

After unpacking, rwml.bench.results.load("stageC") reads it (default folder ~/rwml_results/results) and
scripts/bench_corrector.py rebuilds every table and figure of docs/benchmarks/corrector_lstm.md.
The asset, its size and SHA-256 are listed in rwml/bench/releases.json.
"""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

RELEASES = Path(__file__).with_name("releases.json")
DEST = Path.home() / "rwml_results"


def releases():
    return json.loads(RELEASES.read_text(encoding="utf-8")) if RELEASES.exists() else {}


def latest():
    r = releases()
    if not r:
        raise SystemExit("no release asset is listed in rwml/bench/releases.json")
    return max(r.items(), key=lambda kv: kv[1]["created"])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unpack(path, dest=DEST, expected=None):
    """checks the SHA-256 against releases.json (or ``expected``) and unpacks under dest; returns dest/results"""
    path, dest = Path(path), Path(dest)
    digest = sha256(path)
    known = {v["sha256"]: k for k, v in releases().items()}
    if expected and digest != expected:
        raise ValueError(f"{path.name}: SHA-256 {digest} differs from the expected {expected}")
    if not expected and digest not in known:
        raise ValueError(f"{path.name}: SHA-256 {digest} is not a listed release asset")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.startswith(("/", "..")) or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                raise ValueError(f"unsafe member in the archive: {m.name}")
        tf.extractall(dest)
    return dest / "results"


def download(dest=DEST):
    import urllib.request
    name, r = latest()
    if not r.get("url"):
        raise SystemExit(f"{name} is not published yet (no URL in releases.json); ask the maintainers for the file "
                         "and use --file")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    f = dest / r["file"]
    urllib.request.urlretrieve(r["url"], f)
    return unpack(f, dest, r["sha256"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rwml.bench.release")
    ap.add_argument("--file")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--dest", default=str(DEST))
    a = ap.parse_args(argv)
    if a.file:
        print("unpacked to", unpack(a.file, a.dest))
    elif a.download:
        print("unpacked to", download(a.dest))
    else:
        for k, v in releases().items():
            print(f"{k}: {v['file']}, {v['bytes'] / 1e6:.1f} MB, sha256 {v['sha256']}, "
                  f"{v.get('url') or 'not published yet'}; stages {', '.join(v['stages'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
