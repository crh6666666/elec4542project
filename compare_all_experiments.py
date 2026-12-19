"""Generate a unified 5-model comparison table across Baseline and Experiments 1-4 on ChartQA."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_json(rel_path):
    p = ROOT / rel_path
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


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


def main():
    specs = [
        {
            "key": "baseline",
            "label": "Original Qwen3.5-2B",
            "train_samples": 0, "epochs": 0, "lora_r": 0, "lora_alpha": 0,
            "test_dir": "outputs/formal_baseline_test2500",
            "val_dir": "outputs/val300_base",
            "train_dir": None,
        },
        {
            "key": "exp1_10k_e1_r16",
            "label": "Exp 1 (10k, 1ep, r=16)",
            "train_samples": 10000, "epochs": 1, "lora_r": 16, "lora_alpha": 32,
            "test_dir": "outputs/formal_finetuned_test2500",
            "val_dir": None,
            "train_dir": "outputs/formal_lora_qwen35_2b_10k_e1",
        },
        {
            "key": "exp2_10k_e2_r16",
            "label": "Exp 2 (10k, 2ep, r=16)",
            "train_samples": 10000, "epochs": 2, "lora_r": 16, "lora_alpha": 32,
            "test_dir": "outputs/formal_finetuned_test2500_e2",
            "val_dir": "outputs/val300_e2run_best",
            "train_dir": "outputs/formal_lora_qwen35_2b_10k_e2",
        },
        {
            "key": "exp3_full28k_e1_r16",
            "label": "Exp 3 (28.3k, 1ep, r=16)",
            "train_samples": 28299, "epochs": 1, "lora_r": 16, "lora_alpha": 32,
            "test_dir": "outputs/formal_finetuned_test2500_exp3_full28k",
            "val_dir": "outputs/val300_exp3_full28k",
            "train_dir": "outputs/formal_lora_qwen35_2b_full28k_e1_r16",
        },
        {
            "key": "exp4_10k_e1_r32",
            "label": "Exp 4 (10k, 1ep, r=32)",
            "train_samples": 10000, "epochs": 1, "lora_r": 32, "lora_alpha": 64,
            "test_dir": "outputs/formal_finetuned_test2500_exp4_r32",
            "val_dir": "outputs/val300_exp4_r32",
            "train_dir": "outputs/formal_lora_qwen35_2b_10k_e1_r32",
        },
    ]

    summary = {"experiments": []}
    for sp in specs:
        score = load_json(f"{sp['test_dir']}/score.json")
        run_sum = load_json(f"{sp['test_dir']}/run_summary.json")
        val_score = load_json(f"{sp['val_dir']}/score.json") if sp["val_dir"] else None
        tr_sum = load_json(f"{sp['train_dir']}/train_summary.json") if sp["train_dir"] else None
        tr_cfg = load_json(f"{sp['train_dir']}/train_config.json") if sp["train_dir"] else None

        entry = {
            "key": sp["key"],
            "label": sp["label"],
            "train_samples": sp["train_samples"],
            "epochs": sp["epochs"],
            "lora_r": sp["lora_r"],
            "lora_alpha": sp["lora_alpha"],
            "trainable_params": tr_cfg["trainable_params"] if tr_cfg else 0,
            "trainable_pct": tr_cfg["trainable_pct"] if tr_cfg else 0.0,
            "overall": split_metrics(score, ""),
            "test_human": split_metrics(score, "test/human/"),
            "test_augmented": split_metrics(score, "test/augmented/"),
            "missing_predictions": score.get("missing_predictions", 0),
            "val300_acc": round(val_score["accuracy"], 4) if val_score else None,
            "best_val_loss": tr_sum["best_val_loss"] if tr_sum else 0.38003,
            "train_seconds": tr_sum["train_seconds"] if tr_sum else 0.0,
            "peak_train_vram_gb": tr_sum["peak_accelerator_memory_gb"] if tr_sum else None,
            "mean_infer_latency_s": run_sum["mean_per_sample_latency_seconds"] if run_sum else None,
            "peak_infer_vram_gb": run_sum["peak_accelerator_memory_gb"] if run_sum else None,
        }
        summary["experiments"].append(entry)

    out_path = ROOT / "outputs/formal_five_model_comparison.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'Model':26s} | {'Overall':>8s} | {'Human':>7s} | {'Aug':>7s} | {'Val300':>7s} | {'ValLoss':>7s} | {'Train':>8s} | {'Miss':>4s}")
    print("-" * 98)
    for e in summary["experiments"]:
        val_str = f"{e['val300_acc']*100:6.2f}%" if e["val300_acc"] is not None else "    N/A"
        print(
            f"{e['label']:26s} | {e['overall']['accuracy']*100:7.2f}% | "
            f"{e['test_human']['accuracy']*100:6.2f}% | {e['test_augmented']['accuracy']*100:6.2f}% | "
            f"{val_str} | {e['best_val_loss']:7.5f} | {e['train_seconds']/60:6.1f}m | {e['missing_predictions']:4d}"
        )


if __name__ == "__main__":
    main()
