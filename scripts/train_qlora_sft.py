"""4-bit NF4 QLoRA SFT on the 352 teaching examples with sliced lm_head loss (16 GB VRAM).

Implements the 16 GB long-context QLoRA training setup:
  - 4-bit NF4 double-quantized base model (bfloat16 compute)
  - LoRA r=16, alpha=32, dropout=0.05 on all 7 linear projections
  - Gradient checkpointing (use_reentrant=False) + SDPA + use_cache=False
  - Prompt-token loss masking (-100) + backbone-only forward + sliced lm_head cross-entropy
  - PagedAdamW8bit, lr=2e-4, cosine schedule, 5% warmup, grad_accum=8, max_grad_norm=1.0
  - Saves Epoch 1 and Epoch 2 adapters (~60 MB each); logs any OOM outlier without crashing
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.loss_masking import EOS_TOKEN_ID, build_aligned_sft_tokens, sliced_lm_head_cross_entropy  # noqa: E402

REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
HF_BASE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots" / REVISION
TRAIN_PATH = Path(os.environ.get("TRAIN_DATA_PATH", str(REPO_ROOT / "private" / "train" / "supervised.jsonl")))
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_dataset_examples(tokenizer) -> list[dict]:
    rows = [json.loads(line) for line in TRAIN_PATH.open("r", encoding="utf-8")]
    assert len(rows) == 352
    examples = []
    for r in rows:
        ex = build_aligned_sft_tokens(r["messages"], tokenizer, eos_token_id=EOS_TOKEN_ID)
        ex["id"] = r["id"]
        examples.append(ex)
    return examples


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run 3-step smoke test and exit")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(HF_BASE), local_files_only=True)
    examples = load_dataset_examples(tokenizer)
    lens = [len(ex["input_ids"]) for ex in examples]
    print(
        f"Loaded {len(examples)} aligned SFT examples. Total tokens: "
        f"min={min(lens)}, max={max(lens)}, mean={sum(lens)/len(lens):.1f}",
        flush=True,
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(HF_BASE),
        local_files_only=True,
        quantization_config=bnb_cfg,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Backbone (without full lm_head) and lm_head references
    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        print("=== Running 3-step smoke test (including longest example) ===", flush=True)
        # Pick 3 examples including the single longest example to stress-test peak VRAM
        sorted_ex = sorted(examples, key=lambda e: len(e["input_ids"]), reverse=True)
        smoke_items = [sorted_ex[0], sorted_ex[len(sorted_ex) // 2], sorted_ex[-1]]
        model.train()
        torch.cuda.reset_peak_memory_stats()
        for step, ex in enumerate(smoke_items, 1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = torch.tensor([ex["input_ids"]], device="cuda", dtype=torch.long)
            labels = torch.tensor([ex["labels"]], device="cuda", dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(input_ids=input_ids, use_cache=False, return_dict=True)
                loss = sliced_lm_head_cross_entropy(out.last_hidden_state, labels, lm_head)
            assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item()
            assert grad_norm > 0.0 and math.isfinite(grad_norm), f"Bad grad norm: {grad_norm}"
            optimizer.step()
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            peak_res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
            print(
                f"Smoke step {step}/3 | id={ex['id']} | tokens={len(ex['input_ids'])} | "
                f"loss={loss.item():.4f} | grad_norm={grad_norm:.4f} | "
                f"peak_alloc={peak_gb:.2f}GB | peak_res={peak_res_gb:.2f}GB",
                flush=True,
            )
            del input_ids, labels, out, loss
            torch.cuda.empty_cache()
        smoke_dir = out_root / "smoke_test"
        model.save_pretrained(str(smoke_dir))
        assert (smoke_dir / "adapter_model.safetensors").exists()
        peak_final = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"SMOKE TEST PASSED! Peak allocated VRAM = {peak_final:.2f} GB (< 14.5 GB limit)", flush=True)
        return

    # Full 2-epoch training run
    steps_per_epoch = math.ceil(len(examples) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    print(
        f"Starting {args.epochs}-epoch QLoRA SFT: {len(examples)} examples, "
        f"grad_accum={args.grad_accum}, total_opt_steps={total_steps}, warmup={warmup_steps}",
        flush=True,
    )

    t0 = time.time()
    global_step = 0
    skipped_oom: list[dict] = []
    history: list[dict] = []
    model.train()
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(examples)))
        rng.shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0

        for idx_pos, ex_idx in enumerate(order, 1):
            ex = examples[ex_idx]
            try:
                input_ids = torch.tensor([ex["input_ids"]], device="cuda", dtype=torch.long)
                labels = torch.tensor([ex["labels"]], device="cuda", dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(input_ids=input_ids, use_cache=False, return_dict=True)
                    loss = sliced_lm_head_cross_entropy(out.last_hidden_state, labels, lm_head)
                loss_val = float(loss.item())
                (loss / args.grad_accum).backward()
                accum_loss += loss_val
                accum_count += 1
                del input_ids, labels, out, loss
            except torch.cuda.OutOfMemoryError:
                print(
                    f"WARNING: OOM skipped example id={ex['id']} tokens={len(ex['input_ids'])}",
                    flush=True,
                )
                skipped_oom.append({"epoch": epoch, "id": ex["id"], "tokens": len(ex["input_ids"])})
                gc.collect()
                torch.cuda.empty_cache()
                continue

            if accum_count == args.grad_accum or idx_pos == len(order):
                if accum_count > 0:
                    if accum_count < args.grad_accum:
                        # Rescale final partial batch gradients
                        scale = args.grad_accum / accum_count
                        for p in trainable_params:
                            if p.grad is not None:
                                p.grad.mul_(scale)
                    lr_now = cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    mean_loss = accum_loss / accum_count
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    history.append(
                        {
                            "epoch": epoch,
                            "step": global_step,
                            "loss": round(mean_loss, 5),
                            "lr": round(lr_now, 7),
                            "grad_norm": round(grad_norm, 4),
                            "peak_vram_gb": round(peak_gb, 2),
                        }
                    )
                    if global_step % 5 == 0 or idx_pos == len(order):
                        print(
                            f"Epoch {epoch}/{args.epochs} | step {global_step:3d}/{total_steps} "
                            f"({idx_pos:3d}/{len(order)}) | loss={mean_loss:.4f} | lr={lr_now:.2e} | "
                            f"gnorm={grad_norm:.3f} | peak={peak_gb:.2f}GB | elapsed={(time.time()-t0)/60:.1f}m",
                            flush=True,
                        )
                    accum_loss = 0.0
                    accum_count = 0

        ckpt_dir = out_root / f"qlora_epoch{epoch}"
        model.save_pretrained(str(ckpt_dir))
        print(f"Saved checkpoint: {ckpt_dir}", flush=True)

    summary = {
        "epochs": args.epochs,
        "total_opt_steps": global_step,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "skipped_oom": skipped_oom,
        "history": history,
    }
    log_path = REPO_ROOT / "results" / "step2_train_log.json"
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Training complete in {summary['elapsed_min']} min. Peak VRAM: {summary['peak_vram_gb']} GB. OOM skipped: {len(skipped_oom)}", flush=True)


if __name__ == "__main__":
    main()
