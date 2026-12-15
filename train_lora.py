"""Supervised LoRA fine-tuning for Qwen/Qwen3.5-2B on ChartQA with answer-only loss masking.

Key design guarantees:
1. Uses the exact same prompt, message layout, enable_thinking=False chat template,
   and AutoProcessor image handling as run_inference.py.
2. Computes cross-entropy loss ONLY on the target answer tokens (+ <|im_end|>);
   all prompt, image, and empty-<think> tokens are masked with label = -100.
3. Supports --dry-run-masking to verify token alignment and answer-only masking
   on CPU/Mac without loading the 2B model weights.
4. Saves PEFT adapters to <output-dir>/best_adapter (selected by val loss) and
   <output-dir>/last_adapter, directly loadable via:
     python run_inference.py --adapter <output-dir>/best_adapter ...
"""

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from run_inference import (
    DEFAULT_MODEL_ID,
    DEFAULT_PROMPT,
    ROOT,
    accelerator_info,
    build_user_text,
    memory_now,
    package_versions,
    pick_device,
    resolve_image,
    sha256_file,
    system_info,
)

DEFAULT_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
# Covers language attention/MLP projections plus vision-to-language merger layers.
DEFAULT_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,linear_fc1,linear_fc2"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_labeled_samples(path, max_samples=None, seed=42):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            label = row.get("label")
            if isinstance(label, list):
                label = label[0] if label else None
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{path}:{line_number} missing non-empty label")
            rows.append({
                "id": row["id"],
                "image_path": row["image_path"],
                "query": row["query"],
                "answer": label.strip(),
            })
    if max_samples is not None and max_samples < len(rows):
        rng = random.Random(seed)
        rows = rng.sample(rows, max_samples)
    return rows


def encode_training_example(processor, sample, prompt, enable_thinking=False):
    """Build model inputs with answer-only labels (-100 for all prompt & image tokens)."""
    image_file = resolve_image(sample["image_path"])
    with Image.open(image_file) as raw_image:
        image = raw_image.convert("RGB")

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": build_user_text(prompt, sample["query"])},
        ],
    }]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    answer_suffix = f"{sample['answer']}<|im_end|>\n"
    full_text = prompt_text + answer_suffix

    prompt_inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    full_inputs = processor(text=[full_text], images=[image], return_tensors="pt")

    prompt_ids = prompt_inputs["input_ids"][0]
    full_ids = full_inputs["input_ids"][0]

    # Find exact prefix match length so we never accidentally supervise prompt tokens.
    prefix_len = 0
    limit = min(len(prompt_ids), len(full_ids))
    while prefix_len < limit and int(prompt_ids[prefix_len]) == int(full_ids[prefix_len]):
        prefix_len += 1
    if prefix_len == 0 or prefix_len >= len(full_ids):
        raise RuntimeError(
            f"Invalid prompt/answer boundary for {sample['id']}: "
            f"prefix_len={prefix_len}, prompt_len={len(prompt_ids)}, full_len={len(full_ids)}"
        )

    labels = full_inputs["input_ids"].clone()
    labels[:, :prefix_len] = -100
    full_inputs["labels"] = labels
    return full_inputs, prefix_len


def evaluate_val_loss(model, processor, val_samples, prompt, enable_thinking, device):
    import torch

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for sample in val_samples:
            batch, _ = encode_training_example(processor, sample, prompt, enable_thinking)
            batch = {k: v.to(device) for k, v in batch.items()}
            n_sup = int((batch["labels"] != -100).sum().item())
            out = model(**batch)
            total_loss += float(out.loss.item()) * n_sup
            total_tokens += n_sup
    model.train()
    return total_loss / max(total_tokens, 1)


def run_dry_masking_check(processor, samples, prompt, enable_thinking, count=3):
    print(f"=== Dry-run answer-only loss masking check ({min(count, len(samples))} samples) ===")
    for sample in samples[:count]:
        batch, prefix_len = encode_training_example(processor, sample, prompt, enable_thinking)
        input_ids = batch["input_ids"][0]
        labels = batch["labels"][0]
        masked_count = int((labels == -100).sum().item())
        supervised_ids = input_ids[labels != -100]
        decoded_supervised = processor.tokenizer.decode(supervised_ids, skip_special_tokens=False)
        print(
            f"id={sample['id']} total_tokens={len(input_ids)} masked={masked_count} "
            f"supervised={len(supervised_ids)} target={sample['answer']!r} "
            f"supervised_text={decoded_supervised!r}"
        )
        assert masked_count == prefix_len, "Masked count must equal prompt prefix length"
        assert sample["answer"] in decoded_supervised, "Supervised tokens must contain target answer"
    print("Masking check passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-file", type=Path, default=ROOT / "data/chartqa/splits/train_human.jsonl")
    parser.add_argument("--val-file", type=Path, default=ROOT / "data/chartqa/splits/val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/lora_qwen35_2b_run1")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default=DEFAULT_TARGET_MODULES)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200, help="Evaluate on val every N optimizer steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume from a full training checkpoint dir")
    parser.add_argument("--dry-run-masking", action="store_true", help="Only verify masking without loading model")
    args = parser.parse_args()

    from transformers import AutoProcessor

    train_samples = load_labeled_samples(args.train_file, args.max_train_samples, seed=args.seed)
    val_samples = load_labeled_samples(args.val_file, args.max_val_samples, seed=args.seed)
    processor = AutoProcessor.from_pretrained(args.model_id, revision=args.revision)

    if args.dry_run_masking:
        run_dry_masking_check(processor, train_samples, args.prompt, args.enable_thinking)
        return

    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    transformers.set_seed(args.seed)
    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dry_masking_check(processor, train_samples, args.prompt, args.enable_thinking, count=2)

    t_load = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, revision=args.revision, dtype=dtype, use_kernels=False
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    if args.resume_from:
        model = PeftModel.from_pretrained(model, str(args.resume_from), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    model.to(device)
    model.print_trainable_parameters()
    load_seconds = time.perf_counter() - t_load

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)

    steps_per_epoch = math.ceil(len(train_samples) / args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    train_config = {
        "created_at_utc": utc_now(),
        "model_id": args.model_id,
        "revision": args.revision,
        "train_file": str(args.train_file),
        "train_sha256": sha256_file(args.train_file),
        "val_file": str(args.val_file),
        "val_sha256": sha256_file(args.val_file),
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "prompt": args.prompt,
        "enable_thinking": args.enable_thinking,
        "loss_masking": "answer-only (-100 on all prompt, image, and empty-<think> tokens)",
        "device": device,
        "dtype": args.dtype,
        "epochs": args.epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_opt_steps": total_opt_steps,
        "lr": args.lr,
        "lr_scheduler": "cosine_with_warmup",
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "grad_accum": args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "gradient_checkpointing": args.gradient_checkpointing,
        "trainable_params": n_trainable,
        "total_params": total_params,
        "trainable_pct": round(100.0 * n_trainable / total_params, 4),
        "seed": args.seed,
        "resumed_from": str(args.resume_from) if args.resume_from else None,
        "model_load_seconds": round(load_seconds, 2),
        "system": system_info(),
        "accelerator": accelerator_info(device),
        "packages": package_versions([
            "torch", "torchvision", "transformers", "accelerate", "peft", "Pillow", "datasets"
        ]),
    }
    (output_dir / "train_config.json").write_text(json.dumps(train_config, indent=2) + "\n", encoding="utf-8")

    def save_full_checkpoint(ckpt_dir, epoch_idx, sample_pos, step_idx, best_loss, hist, elapsed_s, init_loss, peak_mem):
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        processor.save_pretrained(ckpt_dir)
        state = {
            "epoch": epoch_idx,
            "sample_pos": sample_pos,
            "opt_step": step_idx,
            "best_val_loss": best_loss,
            "initial_val_loss": init_loss,
            "history": hist,
            "elapsed_train_seconds": elapsed_s,
            "peak_memory": peak_mem,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "py_random_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(state, ckpt_dir / "training_state.pt")

    start_epoch = 1
    resume_sample_pos = 0
    prior_elapsed = 0.0
    if args.resume_from:
        state = torch.load(args.resume_from / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["py_random_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        opt_step = state["opt_step"]
        best_val_loss = state["best_val_loss"]
        init_val_loss = state["initial_val_loss"]
        history = state["history"]
        prior_elapsed = state.get("elapsed_train_seconds", 0.0)
        peak_memory = max(state.get("peak_memory", 0.0), memory_now(device) or 0.0)
        if state["sample_pos"] >= len(train_samples):
            start_epoch = state["epoch"] + 1
            resume_sample_pos = 0
        else:
            start_epoch = state["epoch"]
            resume_sample_pos = state["sample_pos"]
        print(
            f"Resumed from {args.resume_from}: epoch={start_epoch}, sample_pos={resume_sample_pos}, "
            f"opt_step={opt_step}, best_val_loss={best_val_loss:.4f}",
            flush=True,
        )
    else:
        init_val_loss = evaluate_val_loss(model, processor, val_samples, args.prompt, args.enable_thinking, device)
        print(f"[step 0] initial val_loss = {init_val_loss:.4f}", flush=True)
        best_val_loss = init_val_loss
        history = [{"step": 0, "epoch": 0, "val_loss": round(init_val_loss, 5)}]
        opt_step = 0
        peak_memory = memory_now(device) or 0.0

    t_train = time.perf_counter()
    running_loss = 0.0
    running_count = 0
    last_eval_step = -1
    last_val_loss = best_val_loss
    best_step = 0
    optimizer.zero_grad()

    for epoch in range(start_epoch, args.epochs + 1):
        order = list(range(len(train_samples)))
        random.Random(args.seed + epoch).shuffle(order)
        skip = resume_sample_pos if epoch == start_epoch else 0
        for idx, sample_idx in enumerate(order, 1):
            if idx <= skip:
                continue
            batch, _ = encode_training_example(
                processor, train_samples[sample_idx], args.prompt, args.enable_thinking
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            running_count += 1

            is_step = (idx % args.grad_accum == 0) or (idx == len(order))
            if is_step:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                mem = memory_now(device)
                if mem is not None:
                    peak_memory = max(peak_memory, mem)

                if opt_step % args.log_every == 0 or opt_step == total_opt_steps:
                    avg_loss = running_loss / max(running_count, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[epoch {epoch}/{args.epochs} step {opt_step}/{total_opt_steps}] "
                        f"train_loss={avg_loss:.4f} lr={lr_now:.2e}",
                        flush=True,
                    )
                    history.append({
                        "step": opt_step, "epoch": epoch,
                        "train_loss": round(avg_loss, 5), "lr": lr_now,
                    })
                    running_loss = 0.0
                    running_count = 0

                if args.eval_every > 0 and opt_step % args.eval_every == 0:
                    val_loss = evaluate_val_loss(
                        model, processor, val_samples, args.prompt, args.enable_thinking, device
                    )
                    last_eval_step = opt_step
                    last_val_loss = val_loss
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"[step {opt_step}] val_loss = {val_loss:.4f} (best={best_val_loss:.4f}) lr={lr_now:.2e}",
                        flush=True,
                    )
                    history.append({"step": opt_step, "epoch": epoch, "val_loss": round(val_loss, 5), "lr": lr_now})
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_step = opt_step
                        model.save_pretrained(output_dir / "best_adapter")
                        processor.save_pretrained(output_dir / "best_adapter")
                    save_full_checkpoint(
                        output_dir / "checkpoint_latest",
                        epoch, idx, opt_step, best_val_loss, history,
                        prior_elapsed + (time.perf_counter() - t_train), init_val_loss, peak_memory,
                    )

        if last_eval_step == opt_step:
            val_loss = last_val_loss
        else:
            val_loss = evaluate_val_loss(model, processor, val_samples, args.prompt, args.enable_thinking, device)
            last_eval_step = opt_step
            last_val_loss = val_loss
            history.append({"step": opt_step, "epoch": epoch, "val_loss": round(val_loss, 5), "lr": scheduler.get_last_lr()[0]})
        print(f"[end of epoch {epoch}] val_loss = {val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = opt_step
            model.save_pretrained(output_dir / "best_adapter")
            processor.save_pretrained(output_dir / "best_adapter")

        epoch_dir = output_dir / f"epoch_{epoch}_adapter"
        model.save_pretrained(epoch_dir)
        processor.save_pretrained(epoch_dir)
        save_full_checkpoint(
            output_dir / f"checkpoint_epoch_{epoch}",
            epoch, len(train_samples), opt_step, best_val_loss, history,
            prior_elapsed + (time.perf_counter() - t_train), init_val_loss, peak_memory,
        )
        save_full_checkpoint(
            output_dir / "checkpoint_latest",
            epoch, len(train_samples), opt_step, best_val_loss, history,
            prior_elapsed + (time.perf_counter() - t_train), init_val_loss, peak_memory,
        )

    model.save_pretrained(output_dir / "last_adapter")
    processor.save_pretrained(output_dir / "last_adapter")

    train_seconds = prior_elapsed + (time.perf_counter() - t_train)
    summary = {
        "finished_at_utc": utc_now(),
        "optimizer_steps": opt_step,
        "initial_val_loss": round(init_val_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "best_val_step": best_step,
        "train_seconds": round(train_seconds, 2),
        "peak_accelerator_memory_gb": round(peak_memory, 2) if peak_memory else None,
        "best_adapter_dir": str(output_dir / "best_adapter"),
        "last_adapter_dir": str(output_dir / "last_adapter"),
        "epoch_adapter_dirs": [str(output_dir / f"epoch_{e}_adapter") for e in range(1, args.epochs + 1)],
        "history": history,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
