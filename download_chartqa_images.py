"""Download and extract ChartQA PNG images matching download_manifest.json.

Downloads the official vis-nlp/ChartQA archive for the exact commit recorded in
data/chartqa/download_manifest.json, extracts train/val/test PNGs into
data/chartqa/images/{split}/, and verifies every image referenced by
data/chartqa/raw/*.json exists on disk.
"""

import argparse
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/chartqa"
SPLITS = ("train", "val", "test")


def expected_images(split):
    names = set()
    for kind in ("human", "augmented"):
        rows = json.loads((DATA / "raw" / f"{split}_{kind}.json").read_text(encoding="utf-8"))
        names.update(row["imgname"] for row in rows)
    return names


def check_existing(splits):
    missing = {}
    for split in splits:
        target = DATA / "images" / split
        need = expected_images(split)
        miss = sorted(name for name in need if not (target / name).is_file())
        missing[split] = (len(need), miss)
    return missing


def download_file(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "elec4542-chartqa-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        total = 0
        chunk = 1024 * 1024
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            out.write(buf)
            total += len(buf)
            if total % (50 * chunk) == 0:
                print(f"  downloaded {total / (1024 * 1024):.0f} MB...", flush=True)
    print(f"Downloaded {total / (1024 * 1024):.1f} MB -> {dest.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--keep-zip", type=Path, default=None, help="Optional path to reuse/save the archive zip")
    args = parser.parse_args()

    manifest = json.loads((DATA / "download_manifest.json").read_text(encoding="utf-8"))
    commit = manifest["commit"]
    repo = manifest["repository"].rstrip("/")
    zip_url = f"{repo}/archive/{commit}.zip"

    before = check_existing(args.splits)
    if all(not miss for _, miss in before.values()):
        print("All required images are already present:")
        for split, (total, _) in before.items():
            print(f"  {split}: {total}/{total}")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = args.keep_zip if args.keep_zip else Path(tmpdir) / f"ChartQA-{commit}.zip"
        if not zip_path.is_file():
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Fetching {zip_url}", flush=True)
            download_file(zip_url, zip_path)
        else:
            print(f"Reusing existing archive {zip_path}", flush=True)

        prefix = f"ChartQA-{commit}/ChartQA Dataset/"
        want = {}
        for split in args.splits:
            (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
            want[split] = expected_images(split)

        extracted = {split: 0 for split in args.splits}
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.infolist():
                if member.is_dir() or not member.filename.startswith(prefix):
                    continue
                rel = member.filename[len(prefix):]
                parts = rel.split("/")
                if len(parts) == 3 and parts[0] in want and parts[1] == "png":
                    split, _, name = parts
                    if name in want[split]:
                        dest = DATA / "images" / split / name
                        if not dest.is_file():
                            with zf.open(member) as src, dest.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                            extracted[split] += 1

        print("Extraction summary:", extracted, flush=True)

    after = check_existing(args.splits)
    ok = True
    for split, (total, miss) in after.items():
        present = total - len(miss)
        print(f"Verified {split}: {present}/{total} images present (missing {len(miss)})")
        if miss:
            ok = False
            print(f"  first missing: {miss[:5]}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
