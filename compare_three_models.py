"""Compare Original Qwen3.5-2B, LoRA 10k 1 epoch, and LoRA 10k 2 epochs on ChartQA."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_metrics(score_json, prefix=""):
    rows = [r for r in score_json["results"] if r["id"].startswith(prefix)]
    correct = sum(1 for r in rows if r["correct"])
    total = len(rows)
    return {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
    }


def pair_diff(refs, score_a, score_b, prefix=""):
    map_a = {r["id"]: r for r in score_a["results"]}
    map_b = {r["id"]: r for r in score_b["results"]}
    ids = [i for i in refs if i.startswith(prefix)]
    imp = [i for i in ids if not map_a[i]["correct"] and map_b[i]["correct"]]
    reg = [i for i in ids if map_a[i]["correct"] and not map_b[i]["correct"]]
    return {
        "improved": len(imp),
        "regressed": len(reg),
        "net_change": len(imp) - len(reg),
        "sample_improved": [
            {
                "id": i, "imgname": refs[i]["imgname"], "query": refs[i]["query"],
                "ref": refs[i]["label"][0], "before": map_a[i]["prediction"], "after": map_b[i]["prediction"],
            }
            for i in imp[:10]
        ],
        "sample_regressed": [
            {
                "id": i, "imgname": refs[i]["imgname"], "query": refs[i]["query"],
                "ref": refs[i]["label"][0], "before": map_a[i]["prediction"], "after": map_b[i]["prediction"],
            }
            for i in reg[:10]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=ROOT / "outputs/formal_baseline_test2500")
    parser.add_argument("--e1-test-dir", type=Path, default=ROOT / "outputs/formal_finetuned_test2500")
    parser.add_argument("--e1-train-dir", type=Path, default=ROOT / "outputs/formal_lora_qwen35_2b_10k_e1")
    parser.add_argument("--e2-test-dir", type=Path, default=ROOT / "outputs/formal_finetuned_test2500_e2")
    parser.add_argument("--e2-train-dir", type=Path, default=ROOT / "outputs/formal_lora_qwen35_2b_10k_e2")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/formal_three_model_comparison.json")
    args = parser.parse_args()

    refs = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT / "data/chartqa/splits/test.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    s_base = load_json(args.base_dir / "score.json")
    s_e1 = load_json(args.e1_test_dir / "score.json")
    s_e2 = load_json(args.e2_test_dir / "score.json")

    sum_base = load_json(args.base_dir / "run_summary.json")
    sum_e1 = load_json(args.e1_test_dir / "run_summary.json")
    sum_e2 = load_json(args.e2_test_dir / "run_summary.json")
    tr_e1 = load_json(args.e1_train_dir / "train_summary.json")
    tr_e2 = load_json(args.e2_train_dir / "train_summary.json")

    report = {
        "models": {
            "original_qwen35_2b": {
                "overall": split_metrics(s_base, ""),
                "test_human": split_metrics(s_base, "test/human/"),
                "test_augmented": split_metrics(s_base, "test/augmented/"),
                "mean_latency_s": sum_base["mean_per_sample_latency_seconds"],
                "peak_infer_vram_gb": sum_base["peak_accelerator_memory_gb"],
                "train_seconds": 0.0,
                "best_val_loss": tr_e1["initial_val_loss"],
            },
            "lora_10k_1epoch": {
                "overall": split_metrics(s_e1, ""),
                "test_human": split_metrics(s_e1, "test/human/"),
                "test_augmented": split_metrics(s_e1, "test/augmented/"),
                "mean_latency_s": sum_e1["mean_per_sample_latency_seconds"],
                "peak_infer_vram_gb": sum_e1["peak_accelerator_memory_gb"],
                "train_seconds": tr_e1["train_seconds"],
                "peak_train_vram_gb": tr_e1["peak_accelerator_memory_gb"],
                "best_val_loss": tr_e1["best_val_loss"],
            },
            "lora_10k_2epochs": {
                "overall": split_metrics(s_e2, ""),
                "test_human": split_metrics(s_e2, "test/human/"),
                "test_augmented": split_metrics(s_e2, "test/augmented/"),
                "mean_latency_s": sum_e2["mean_per_sample_latency_seconds"],
                "peak_infer_vram_gb": sum_e2["peak_accelerator_memory_gb"],
                "train_seconds": tr_e2["train_seconds"],
                "peak_train_vram_gb": tr_e2["peak_accelerator_memory_gb"],
                "best_val_loss": tr_e2["best_val_loss"],
            },
        },
        "diffs": {
            "e2_vs_base_overall": pair_diff(refs, s_base, s_e2, ""),
            "e2_vs_e1_overall": pair_diff(refs, s_e1, s_e2, ""),
            "e2_vs_e1_human": pair_diff(refs, s_e1, s_e2, "test/human/"),
            "e2_vs_e1_augmented": pair_diff(refs, s_e1, s_e2, "test/augmented/"),
        },
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, m in report["models"].items():
        print(
            f"{name:20s}: overall={m['overall']['accuracy']*100:.2f}% ({m['overall']['correct']}/2500) | "
            f"human={m['test_human']['accuracy']*100:.2f}% | aug={m['test_augmented']['accuracy']*100:.2f}% | "
            f"val_loss={m['best_val_loss']} | train={m['train_seconds']}s"
        )
    d = report["diffs"]["e2_vs_e1_overall"]
    print(f"2 epochs vs 1 epoch (overall): +{d['improved']} improved / -{d['regressed']} regressed (net {d['net_change']:+d})")


if __name__ == "__main__":
    main()
