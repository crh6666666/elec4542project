"""Compare pre-trained baseline vs LoRA fine-tuned predictions on official ChartQA test set."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    refs = {
        json.loads(line)["id"]: json.loads(line)
        for line in (ROOT / "data/chartqa/splits/test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    base_s = json.loads((ROOT / "outputs/formal_baseline_test2500/score.json").read_text(encoding="utf-8"))
    ft_s = json.loads((ROOT / "outputs/formal_finetuned_test2500/score.json").read_text(encoding="utf-8"))
    base_sum = json.loads((ROOT / "outputs/formal_baseline_test2500/run_summary.json").read_text(encoding="utf-8"))
    ft_sum = json.loads((ROOT / "outputs/formal_finetuned_test2500/run_summary.json").read_text(encoding="utf-8"))
    tr_sum = json.loads((ROOT / "outputs/formal_lora_qwen35_2b_10k_e1/train_summary.json").read_text(encoding="utf-8"))
    tr_cfg = json.loads((ROOT / "outputs/formal_lora_qwen35_2b_10k_e1/train_config.json").read_text(encoding="utf-8"))

    base_map = {r["id"]: r for r in base_s["results"]}
    ft_map = {r["id"]: r for r in ft_s["results"]}

    def stats(prefix=""):
        ids = [i for i in refs if i.startswith(prefix)]
        bc = sum(base_map[i]["correct"] for i in ids)
        fc = sum(ft_map[i]["correct"] for i in ids)
        imp = [i for i in ids if not base_map[i]["correct"] and ft_map[i]["correct"]]
        reg = [i for i in ids if base_map[i]["correct"] and not ft_map[i]["correct"]]
        both_ok = sum(1 for i in ids if base_map[i]["correct"] and ft_map[i]["correct"])
        both_bad = sum(1 for i in ids if not base_map[i]["correct"] and not ft_map[i]["correct"])
        return {
            "total": len(ids),
            "baseline_correct": bc,
            "baseline_acc": round(bc / len(ids), 4),
            "finetuned_correct": fc,
            "finetuned_acc": round(fc / len(ids), 4),
            "delta_acc": round((fc - bc) / len(ids), 4),
            "improved": len(imp),
            "regressed": len(reg),
            "both_correct": both_ok,
            "both_wrong": both_bad,
            "sample_improved": [
                {
                    "id": i,
                    "imgname": refs[i]["imgname"],
                    "query": refs[i]["query"],
                    "ref": refs[i]["label"][0],
                    "base_pred": base_map[i]["prediction"],
                    "ft_pred": ft_map[i]["prediction"],
                }
                for i in imp[:15]
            ],
            "sample_regressed": [
                {
                    "id": i,
                    "imgname": refs[i]["imgname"],
                    "query": refs[i]["query"],
                    "ref": refs[i]["label"][0],
                    "base_pred": base_map[i]["prediction"],
                    "ft_pred": ft_map[i]["prediction"],
                }
                for i in reg[:15]
            ],
        }

    report = {
        "overall": stats(""),
        "test_human": stats("test/human/"),
        "test_augmented": stats("test/augmented/"),
        "timing_and_memory": {
            "baseline_infer_seconds": base_sum["inference_loop_seconds_this_invocation_excluding_load"],
            "baseline_mean_latency_s": base_sum["mean_per_sample_latency_seconds"],
            "baseline_peak_vram_gb": base_sum["peak_accelerator_memory_gb"],
            "train_seconds": tr_sum["train_seconds"],
            "train_peak_vram_gb": tr_sum["peak_accelerator_memory_gb"],
            "trainable_params": tr_cfg["trainable_params"],
            "trainable_pct": tr_cfg["trainable_pct"],
            "initial_val_loss": tr_sum["initial_val_loss"],
            "best_val_loss": tr_sum["best_val_loss"],
            "finetuned_infer_seconds": ft_sum["inference_loop_seconds_this_invocation_excluding_load"],
            "finetuned_mean_latency_s": ft_sum["mean_per_sample_latency_seconds"],
            "finetuned_peak_vram_gb": ft_sum["peak_accelerator_memory_gb"],
        },
    }
    out_path = ROOT / "outputs/formal_comparison_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for k in ("overall", "test_human", "test_augmented"):
        s = report[k]
        print(
            f"{k:14s}: base={s['baseline_correct']}/{s['total']} ({s['baseline_acc']*100:.2f}%) -> "
            f"ft={s['finetuned_correct']}/{s['total']} ({s['finetuned_acc']*100:.2f}%) | "
            f"delta={s['delta_acc']*100:+.2f}% | +{s['improved']} / -{s['regressed']}"
        )
    print("\n--- Sample Improved (test_human) ---")
    for x in report["test_human"]["sample_improved"][:5]:
        print(f"  {x['id']} ({x['imgname']}): Q={x['query']!r} | ref={x['ref']!r} | base={x['base_pred']!r} -> ft={x['ft_pred']!r}")
    print("\n--- Sample Regressed (test_human) ---")
    for x in report["test_human"]["sample_regressed"][:5]:
        print(f"  {x['id']} ({x['imgname']}): Q={x['query']!r} | ref={x['ref']!r} | base={x['base_pred']!r} -> ft={x['ft_pred']!r}")


if __name__ == "__main__":
    main()
