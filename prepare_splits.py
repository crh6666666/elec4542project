"""Build official ChartQA JSONL split files (train/val/test) for training and evaluation.

Generates ID-aligned JSONL files compatible with both run_inference.py,
score_chartqa.py, and train_lora.py, and verifies every referenced PNG exists.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/chartqa"
SPLITS = ("train", "val", "test")


def build_records(split, verify_images=True):
    records = []
    for source in ("human", "augmented"):
        raw_path = DATA / "raw" / f"{split}_{source}.json"
        rows = json.loads(raw_path.read_text(encoding="utf-8"))
        for idx, row in enumerate(rows):
            img_rel = f"data/chartqa/images/{split}/{row['imgname']}"
            if verify_images and not (ROOT / img_rel).is_file():
                raise FileNotFoundError(f"Missing image for {split}/{source}/{idx}: {img_rel}")
            records.append({
                "id": f"{split}/{source}/{idx}",
                "split": split,
                "source": source,
                "source_row": idx,
                "imgname": row["imgname"],
                "image_path": img_rel,
                "query": row["query"],
                "label": [row["label"]],
            })
    return records


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Seed for optional deterministic dev/train subsets")
    parser.add_argument("--skip-image-check", action="store_true")
    args = parser.parse_args()

    out_dir = DATA / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "files": {}}

    for split in SPLITS:
        rows = build_records(split, verify_images=not args.skip_image_check)
        path = out_dir / f"{split}.jsonl"
        sha = write_jsonl(path, rows)
        manifest["files"][path.name] = {"count": len(rows), "sha256": sha}
        print(f"Wrote {path.relative_to(ROOT)}: {len(rows)} records")

        for source in ("human", "augmented"):
            sub = [r for r in rows if r["source"] == source]
            sub_path = out_dir / f"{split}_{source}.jsonl"
            sub_sha = write_jsonl(sub_path, sub)
            manifest["files"][sub_path.name] = {"count": len(sub), "sha256": sub_sha}

    # Also save a deterministic 500-sample balanced dev test subset (250 human + 250 augmented)
    # for quick sanity checks before full 2,500-sample evaluation.
    rng = random.Random(args.seed)
    test_rows = build_records("test", verify_images=False)
    h_sub = rng.sample([r for r in test_rows if r["source"] == "human"], 250)
    a_sub = rng.sample([r for r in test_rows if r["source"] == "augmented"], 250)
    quick_test = sorted(h_sub + a_sub, key=lambda r: (r["source"], r["source_row"]))
    qt_path = out_dir / f"test_balanced500_seed{args.seed}.jsonl"
    manifest["files"][qt_path.name] = {
        "count": len(quick_test),
        "sampling": f"250 human + 250 augmented from official test, random.Random({args.seed})",
        "sha256": write_jsonl(qt_path, quick_test),
    }
    print(f"Wrote {qt_path.relative_to(ROOT)}: {len(quick_test)} records")

    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
