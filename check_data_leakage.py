"""Verify there is no data leakage across train, validation, and test splits."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_jsonl(rel_path):
    return [
        json.loads(line)
        for line in (ROOT / rel_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_pair(name_a, rows_a, name_b, rows_b):
    id_ov = {r["id"] for r in rows_a} & {r["id"] for r in rows_b}
    img_ov = {r["imgname"] for r in rows_a} & {r["imgname"] for r in rows_b}
    iq_ov = {(r["imgname"], r["query"].strip().lower()) for r in rows_a} & {
        (r["imgname"], r["query"].strip().lower()) for r in rows_b
    }
    q_ov = {r["query"].strip().lower() for r in rows_a} & {r["query"].strip().lower() for r in rows_b}
    return {
        "pair": f"{name_a} vs {name_b}",
        "id_overlap": len(id_ov),
        "imgname_overlap": len(img_ov),
        "img_query_overlap": len(iq_ov),
        "query_text_only_overlap": len(q_ov),
        "leakage_free": len(id_ov) == 0 and len(img_ov) == 0 and len(iq_ov) == 0,
    }


def main():
    splits = {
        "train_formal10k_seed42": load_jsonl("data/chartqa/splits/train_formal10k_seed42.jsonl"),
        "val_formal300_seed42": load_jsonl("data/chartqa/splits/val_formal300_seed42.jsonl"),
        "test_full2500": load_jsonl("data/chartqa/splits/test.jsonl"),
    }
    summary = {
        "splits": {
            name: {
                "num_samples": len(rows),
                "unique_ids": len({r["id"] for r in rows}),
                "unique_images": len({r["imgname"] for r in rows}),
            }
            for name, rows in splits.items()
        },
        "pairwise_checks": [
            check_pair("train_formal10k_seed42", splits["train_formal10k_seed42"], "val_formal300_seed42", splits["val_formal300_seed42"]),
            check_pair("train_formal10k_seed42", splits["train_formal10k_seed42"], "test_full2500", splits["test_full2500"]),
            check_pair("val_formal300_seed42", splits["val_formal300_seed42"], "test_full2500", splits["test_full2500"]),
        ],
    }
    summary["all_leakage_free"] = all(c["leakage_free"] for c in summary["pairwise_checks"])
    out = ROOT / "outputs/data_leakage_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["all_leakage_free"]:
        raise SystemExit("Data leakage detected!")


if __name__ == "__main__":
    main()
