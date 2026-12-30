"""Run the single frozen 740-prompt independent test evaluation (Step 3A).

Evaluates:
  - Condition 1: Untuned Qwen2.5-3B-Instruct + blank JSON template
  - Condition 2: Winning QLoRA SFT checkpoint (checkpoints/qlora_epoch2) + blank JSON template

Zero leakage on missing/ambiguous controls: all 200 `reverse` prompts receive the exact same
blank template `{"face":""}`, while the system prompt states the `not_found`/`ambiguous` rules.
Scores every reply with the exact frozen deterministic scorer (`src/scorer.py`).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
_inference_dir = os.environ.get("INFERENCE_ENGINE_DIR")
if _inference_dir:
    sys.path.insert(0, _inference_dir)

from engine.decode import Generator  # noqa: E402
from engine.network import Decoder, LoRA, REVISION  # noqa: E402

from scripts.run_dev_eval import load_peft_adapter_into_decoder  # noqa: E402
from src.prompts import SYSTEM_RETRIEVAL, append_blank_template, serialize_chat  # noqa: E402
from src.scorer import score_reply  # noqa: E402

TEST_INPUTS = Path(os.environ.get("TEST_INPUTS_PATH", str(REPO_ROOT / "private" / "test" / "inputs.jsonl")))
TEST_PAIRING = Path(os.environ.get("TEST_PAIRING_PATH", str(REPO_ROOT / "private" / "test" / "pairing.jsonl")))
TEST_REFERENCE = Path(os.environ.get("TEST_REFERENCE_PATH", str(REPO_ROOT / "private" / "test" / "reference.jsonl")))
HF_BASE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots" / REVISION


def load_frozen_740() -> list[dict]:
    pair_map = {}
    with TEST_PAIRING.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pair_map[r["id"]] = r
    ref_map = {}
    with TEST_REFERENCE.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ref_map[r["id"]] = r["expected"]

    items = []
    with TEST_INPUTS.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pid = row["id"]
            meta = pair_map[pid]
            expected = ref_map[pid]
            task = meta["task"]  # navigation, direct, reverse, evidence (never leaks absent/ambiguous)
            user_orig = row["messages"][1]["content"]
            user_tmpl = append_blank_template(user_orig, task)
            items.append(
                {
                    "id": pid,
                    "family": meta["family"],
                    "style": meta["style"],
                    "task": task,
                    "control": meta["control"] or "main",
                    "expected": expected,
                    "messages": [
                        {"role": "system", "content": SYSTEM_RETRIEVAL},
                        {"role": "user", "content": user_tmpl},
                    ],
                }
            )
    assert len(items) == 740
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default=None, help="Optional PEFT adapter directory")
    parser.add_argument("--out-csv", type=str, required=True)
    parser.add_argument("--out-raw", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new", type=int, default=1536)
    args = parser.parse_args()

    t0 = time.time()
    items = load_frozen_740()
    tok = Tokenizer.from_file(str(HF_BASE / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    eos = (151645, 151643)

    encoded = []
    for it in items:
        ids = tok.encode(serialize_chat(it["messages"]), add_special_tokens=False).ids
        assert len(ids) + args.max_new <= 32768, f"Prompt {it['id']} too long: {len(ids)}"
        encoded.append(ids)

    max_len = max(len(x) for x in encoded)
    print(
        f"Loaded {len(items)} frozen test prompts. Tokens: min={min(len(x) for x in encoded)}, "
        f"max={max_len}, total={sum(len(x) for x in encoded)}",
        flush=True,
    )

    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model = Decoder.pinned(HF_BASE, device)
    model.eval().requires_grad_(False)

    if args.adapter:
        load_peft_adapter_into_decoder(model, Path(args.adapter))
        print(f"Loaded LoRA adapter: {args.adapter}", flush=True)
    else:
        def _base_only(self, x, dropout):
            return torch.nn.functional.linear(x, self.weight, self.bias)
        LoRA.forward = _base_only
        print("Running base-only Qwen2.5-3B-Instruct (Condition 1)", flush=True)

    gen = Generator(model, args.batch_size, 1, max_len, args.max_new, fast=True, use_graph=True)

    raw_path = Path(args.out_raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    done_map: dict[str, dict] = {}
    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_map[rec["id"]] = rec
        print(f"Resuming: {len(done_map)}/740 already completed", flush=True)

    with raw_path.open("a", encoding="utf-8") as rf:
        for start in range(0, len(items), args.batch_size):
            batch_items = items[start : start + args.batch_size]
            if all(it["id"] in done_map for it in batch_items):
                continue
            batch_ids = [
                torch.tensor(encoded[start + j], device=device, dtype=torch.long)
                for j in range(len(batch_items))
            ]
            outputs = gen.generate(batch_ids, temperature=0.0, rng=None, eos=eos, profile=True)
            for j, (it, out) in enumerate(zip(batch_items, outputs, strict=True)):
                ids_out = out.ids
                if out.finish == "stop" and ids_out and ids_out[-1] in eos:
                    visible_ids = ids_out[:-1]
                    stop_reason = "stop"
                else:
                    visible_ids = ids_out
                    stop_reason = "length" if out.finish == "length" else "stop"
                text = tok.decode(visible_ids, skip_special_tokens=False)
                sc = score_reply(text, stop_reason, it["task"], it["expected"])
                rec = {
                    "id": it["id"],
                    "family": it["family"],
                    "style": it["style"],
                    "task": it["task"],
                    "control": it["control"],
                    "prompt_tokens": len(encoded[start + j]),
                    "gen_tokens": len(ids_out),
                    "stop": stop_reason,
                    "structure": sc["structure"],
                    "exact": sc["exact"],
                    "all_literals": sc["all_literals"],
                    "bucket": sc["bucket"],
                    "issue": sc["issue"],
                    "raw_reply": text,
                }
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rf.flush()
                done_map[it["id"]] = rec
            done_n = min(start + args.batch_size, len(items))
            if done_n % 20 == 0 or done_n == len(items):
                print(
                    f"[{done_n:3d}/740] elapsed={(time.time()-t0)/60:.1f}m "
                    f"prefill={gen.timings['prefill_s']:.2f}s decode={gen.timings['decode_s']:.2f}s "
                    f"peak_MiB={torch.cuda.max_memory_reserved()//(2**20)}",
                    flush=True,
                )

    ordered = [done_map[it["id"]] for it in items]
    fieldnames = [
        "id", "family", "style", "task", "control", "prompt_tokens", "gen_tokens",
        "stop", "structure", "exact", "all_literals", "bucket", "issue",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fieldnames)
        w.writeheader()
        for r in ordered:
            w.writerow({k: r[k] for k in fieldnames})

    c = collections.Counter(r["bucket"] for r in ordered)
    print(
        f"DONE ({args.out_csv}): exact={c['exact_pass']}/740 ({100*c['exact_pass']/740:.1f}%), "
        f"format_only={c['format_only_fail']}, content_fail={c['content_fail']}, both_fail={c['both_fail']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
