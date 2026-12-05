"""Run Qwen3.5 chart question answering on ChartQA-style JSONL samples.

Only the chart image, the question and the answer instruction are given to the
model. Reference labels stay on the scoring side (score_chartqa.py) and are
never read by this script.

Outputs (inside --output-dir):
  run_config.json     model, revision, prompt, thinking, image and generation
                      settings, seed, environment and hardware
  attempts.jsonl      append-only log of every attempt (including failures)
  predictions.jsonl   one record per sample ID for the current config; this is
                      the file read by score_chartqa.py
  run_summary.json    counts, timing and peak accelerator memory

Re-running the same command resumes: samples whose latest record has the same
config hash and status "ok" are reused; failed samples are retried and the
failure stays in attempts.jsonl. Changing any output-affecting setting changes
the config hash, so a different --output-dir should be used for each config.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_PROMPT = "Answer the question based on the chart. Return only the short answer."
EXTRACTION_RULE = (
    "Decode generated tokens with skip_special_tokens=True; if '</think>' occurs keep only "
    "the text after the last '</think>'; take the first non-empty line; remove a leading "
    "'Answer:' / 'Final answer:' prefix, surrounding markdown bold/backticks and quotes, "
    "and a single trailing period. An empty result is stored as prediction=null "
    "(status 'empty_answer') and is scored as wrong."
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def extract_answer(raw_output):
    """Apply EXTRACTION_RULE and return the short answer string or None."""
    text = raw_output
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.replace("<think>", "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    answer = lines[0]
    answer = re.sub(r"^(final\s+answer|answer)\s*[:：]\s*", "", answer, flags=re.IGNORECASE)
    answer = answer.strip()
    for wrapper in ("**", "`", '"', "'"):
        if len(answer) >= 2 * len(wrapper) and answer.startswith(wrapper) and answer.endswith(wrapper):
            answer = answer[len(wrapper):-len(wrapper)].strip()
    if answer.endswith(".") and not answer.endswith(".."):
        answer = answer[:-1].rstrip()
    return answer or None


def load_samples(path):
    samples = []
    seen = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "image_path", "query"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError(f"{path}:{line_number} is missing '{key}'")
            if row["id"] in seen:
                raise ValueError(f"Duplicate id at {path}:{line_number}: {row['id']}")
            seen.add(row["id"])
            # Labels are intentionally dropped here; generation never sees them.
            samples.append({"id": row["id"], "image_path": row["image_path"], "query": row["query"]})
    return samples


def resolve_image(image_path):
    """Sample files store POSIX paths relative to the project root."""
    path = Path(image_path)
    if not path.is_absolute():
        path = ROOT.joinpath(*Path(image_path.replace("\\", "/")).parts)
    return path


def build_user_text(prompt, query):
    return f"{prompt}\nQuestion: {query}"


def pick_device(requested):
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def accelerator_info(device):
    import torch

    info = {"device": device}
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(name=props.name, total_memory_gb=round(props.total_memory / 2**30, 2),
                    cuda_version=torch.version.cuda)
    elif device == "mps":
        info.update(name=f"{system_info().get('cpu', 'Apple Silicon')} GPU (Metal/MPS)",
                    note="MPS shares unified system memory with the CPU")
    return info


def memory_now(device):
    import torch

    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    return None


def system_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "python_executable": sys.executable}
    try:
        if sys.platform == "darwin":
            import subprocess
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["system_memory_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
        elif hasattr(os, "sysconf"):
            info["system_memory_gb"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:  # informational only
        pass
    return info


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_predictions(path, sample_order, latest):
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for sample_id in sample_order:
            if sample_id in latest:
                handle.write(json.dumps(latest[sample_id], ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, default=ROOT / "data/chartqa/samples/train_first10.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Only run the first N samples")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None, help="Model commit hash; resolved and recorded if omitted")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--enable-thinking", action="store_true", help="Default: thinking disabled")
    parser.add_argument("--min-pixels", type=int, default=None, help="Override image processor shortest_edge (pixels)")
    parser.add_argument("--max-pixels", type=int, default=None, help="Override image processor longest_edge (pixels)")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-prompt", action="store_true", help="Print the rendered prompt for each sample")
    args = parser.parse_args()

    import torch
    import transformers
    from huggingface_hub import HfApi
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(args.samples)
    if args.limit:
        samples = samples[: args.limit]

    revision = args.revision
    if revision is None:
        revision = HfApi().model_info(args.model_id).sha
    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)

    random.seed(args.seed)
    transformers.set_seed(args.seed)

    generation = {"max_new_tokens": args.max_new_tokens, "do_sample": False, "num_beams": 1,
                  "temperature": None, "top_p": None, "top_k": None, "repetition_penalty": 1.0}

    t_load = time.perf_counter()
    processor_kwargs = {}
    processor = AutoProcessor.from_pretrained(args.model_id, revision=revision, **processor_kwargs)
    if args.min_pixels or args.max_pixels:
        size = dict(processor.image_processor.size)
        if args.min_pixels:
            size["shortest_edge"] = args.min_pixels
        if args.max_pixels:
            size["longest_edge"] = args.max_pixels
        processor.image_processor.size = size
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, revision=revision, dtype=dtype, use_kernels=False
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.to(device).eval()
    load_seconds = time.perf_counter() - t_load

    ip = processor.image_processor
    image_settings = {
        "image_processor_class": type(ip).__name__,
        "size": dict(ip.size) if getattr(ip, "size", None) else None,
        "patch_size": getattr(ip, "patch_size", None),
        "merge_size": getattr(ip, "merge_size", None),
        "temporal_patch_size": getattr(ip, "temporal_patch_size", None),
        "image_mean": list(ip.image_mean), "image_std": list(ip.image_std),
        "do_resize": getattr(ip, "do_resize", None),
        "input_conversion": "PIL.Image.open(path).convert('RGB'), no manual resizing",
    }
    output_config = {
        "model_id": args.model_id, "revision": revision,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_sha256": (sha256_file(args.adapter / "adapter_model.safetensors")
                           if args.adapter and (args.adapter / "adapter_model.safetensors").exists() else None),
        "device": device, "dtype": args.dtype, "quantization": None,
        "prompt": args.prompt, "user_text_template": "{prompt}\\nQuestion: {query}",
        "message_layout": "single user turn: [image, text]; no system prompt",
        "enable_thinking": args.enable_thinking, "image_settings": image_settings,
        "generation": generation, "seed": args.seed, "extraction_rule": EXTRACTION_RULE,
    }
    config_hash = hashlib.sha256(json.dumps(output_config, sort_keys=True).encode()).hexdigest()[:16]

    run_config = {
        "created_at_utc": utc_now(), "config_hash": config_hash, **output_config,
        "samples_file": str(args.samples.resolve().relative_to(ROOT)) if args.samples.resolve().is_relative_to(ROOT) else str(args.samples),
        "samples_sha256": sha256_file(args.samples), "num_samples": len(samples),
        "batch_size": 1, "model_load_seconds": round(load_seconds, 2),
        "system": system_info(), "accelerator": accelerator_info(device),
        "packages": package_versions(["torch", "torchvision", "transformers", "accelerate", "peft",
                                      "huggingface_hub", "tokenizers", "safetensors", "Pillow",
                                      "datasets", "numpy"]),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
    }
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("config_hash") != config_hash:
            raise SystemExit(f"{config_path} has config_hash {previous.get('config_hash')} but this run is "
                             f"{config_hash}. Use a new --output-dir for a different configuration.")
        run_config["created_at_utc"] = previous.get("created_at_utc", run_config["created_at_utc"])
        run_config["resumed_at_utc"] = utc_now()
    config_path.write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    attempts_path = output_dir / "attempts.jsonl"
    predictions_path = output_dir / "predictions.jsonl"
    latest = {}
    for record in read_jsonl(predictions_path):
        if record.get("config_hash") == config_hash:
            latest[record["id"]] = record
    order = [s["id"] for s in samples]

    image_token_id = model.config.image_token_id if hasattr(model.config, "image_token_id") else None
    if image_token_id is None:
        image_token_id = getattr(getattr(model, "base_model", model).config, "image_token_id", None)

    peak_memory = memory_now(device) or 0.0
    t_run = time.perf_counter()
    newly_run = 0
    for index, sample in enumerate(samples, 1):
        previous = latest.get(sample["id"])
        if previous and previous.get("status") == "ok":
            print(f"[{index}/{len(samples)}] {sample['id']} reused (status ok, same config)")
            continue
        record = {"id": sample["id"], "prediction": None, "raw_output": None, "status": "error",
                  "error": None, "config_hash": config_hash, "image_path": sample["image_path"],
                  "query": sample["query"], "started_at_utc": utc_now()}
        t0 = time.perf_counter()
        try:
            image_file = resolve_image(sample["image_path"])
            record["image_sha256"] = sha256_file(image_file)
            with Image.open(image_file) as raw_image:
                image = raw_image.convert("RGB")
            record["image_size"] = list(image.size)
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": build_user_text(args.prompt, sample["query"])},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=args.enable_thinking)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)
            n_image_tokens = int((inputs["input_ids"] == image_token_id).sum()) if image_token_id is not None else None
            if not n_image_tokens:
                raise RuntimeError("No image tokens found in the model input")
            record["num_input_tokens"] = int(inputs["input_ids"].shape[-1])
            record["num_image_tokens"] = n_image_tokens
            if "image_grid_thw" in inputs:
                record["image_grid_thw"] = inputs["image_grid_thw"][0].tolist()
            if args.show_prompt:
                print("---- rendered prompt ----")
                print(re.sub(r"(<\|image_pad\|>)+", lambda m: f"<|image_pad|>x{len(m.group(0)) // len('<|image_pad|>')}", text))
                print("-------------------------")
            with torch.inference_mode():
                generated = model.generate(**inputs, **generation)
            new_tokens = generated[0, inputs["input_ids"].shape[-1]:]
            raw_output = processor.decode(new_tokens, skip_special_tokens=True)
            record["raw_output"] = raw_output
            record["raw_output_with_special_tokens"] = processor.decode(new_tokens, skip_special_tokens=False)
            record["num_output_tokens"] = int(new_tokens.shape[-1])
            record["hit_max_new_tokens"] = record["num_output_tokens"] >= args.max_new_tokens
            record["prediction"] = extract_answer(raw_output)
            record["status"] = "ok" if record["prediction"] is not None else "empty_answer"
        except Exception as error:  # keep failure records; scoring counts them as wrong
            record["error"] = f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc(limit=5)
            if device == "cuda":
                torch.cuda.empty_cache()
        record["latency_seconds"] = round(time.perf_counter() - t0, 3)
        record["finished_at_utc"] = utc_now()
        mem = memory_now(device)
        if mem is not None:
            peak_memory = max(peak_memory, mem)
        with attempts_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        latest[sample["id"]] = record
        write_predictions(predictions_path, order, latest)
        newly_run += 1
        print(f"[{index}/{len(samples)}] {sample['id']} status={record['status']} "
              f"pred={record['prediction']!r} raw={record['raw_output']!r} "
              f"{record['latency_seconds']}s" + (f" error={record['error']}" if record["error"] else ""))

    run_seconds = time.perf_counter() - t_run
    records = [latest[i] for i in order if i in latest]
    statuses = [r["status"] for r in records]
    latencies = [r["latency_seconds"] for r in records]
    summary = {
        "finished_at_utc": utc_now(), "config_hash": config_hash,
        "expected_samples": len(samples), "records": len(records),
        "ok": statuses.count("ok"), "empty_answer": statuses.count("empty_answer"),
        "error": statuses.count("error"), "missing_records": len(samples) - len(records),
        "newly_run_this_invocation": newly_run,
        "model_load_seconds_this_invocation": round(load_seconds, 2),
        "inference_loop_seconds_this_invocation_excluding_load": round(run_seconds, 2),
        "sum_per_sample_latency_seconds": round(sum(latencies), 2),
        "mean_per_sample_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "peak_accelerator_memory_gb": round(peak_memory, 2) if peak_memory else None,
        "peak_memory_metric": {"cuda": "torch.cuda.max_memory_allocated",
                               "mps": "max torch.mps.driver_allocated_memory after each sample"}.get(device),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
