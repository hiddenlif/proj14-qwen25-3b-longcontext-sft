"""Run dev retrieval evaluation (40 dev receipts x 7 tasks = 280 prompts, answers withheld).

Uses the pinned Qwen/Qwen2.5-3B-Instruct weights (revision aa8e7253...) and the fast
bf16 + Triton KV-cache + CUDA-graph engine, optionally loading a PEFT LoRA adapter.
Scores every reply with the frozen deterministic scorer (`src/scorer.py`).
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import operator
import os
import random
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

# Add repo root and optional external parser/inference paths via environment variables
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
for _env_key in ("ARCHIVE_PARSER_DIR", "INFERENCE_ENGINE_DIR"):
    _extra = os.environ.get(_env_key)
    if _extra:
        sys.path.insert(0, _extra)

from read_native import identify, pages, read as native_read  # noqa: E402
from engine.decode import Generator  # noqa: E402
from engine.network import Decoder, LoRA, REVISION  # noqa: E402

from src.prompts import SYSTEM_DECISION, SYSTEM_RETRIEVAL, append_blank_template, serialize_chat  # noqa: E402
from src.scorer import TASKS, js, score_reply  # noqa: E402

DEV_INPUTS = Path(os.environ.get("DEV_INPUTS_PATH", str(REPO_ROOT / "private" / "dev" / "inputs.jsonl")))
DEV_KEYS = Path(os.environ.get("DEV_KEYS_PATH", str(REPO_ROOT / "private" / "dev" / "keys.jsonl")))
HF_BASE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots" / REVISION


def _digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _randomizer(*ids: str) -> random.Random:
    return random.Random(_digest(js(["fmt40-v1", *ids])))


def build_dev_280() -> list[dict]:
    """Deterministically build the 280 answers-withheld dev prompts with blank templates."""
    items = {}
    with DEV_INPUTS.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            items[r["id"]] = r
    assert len(items) == 40

    keys = {}
    with DEV_KEYS.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in items:
                keys[r["id"]] = r
    assert set(keys) == set(items)

    facts = {}
    for rid, x in items.items():
        k = keys[rid]
        user = x["messages"][1]["content"]
        cover, pp = pages(user)
        obj = native_read(x)
        style = identify(pp)
        slips = obj["tables"]["slips"]
        ins = [(f"D.{j}", a) for j, g in enumerate(slips, 2) for a in g]

        sheet = obj["masters"][k["master"]]
        wide = any(s[2] == "WIDE" for _, s in ins)
        violations = []
        for row in sheet["limits"]:
            field = row[0]
            op = k["operators"][field]
            threshold = k["limits"][field]
            if not {"=": operator.eq, ">=": operator.ge, "<=": operator.le}[op](
                Fraction(k["readings"][field]), Fraction(threshold)
            ):
                violations.append(field)
        decision = {
            "governing_revision": sheet["revision"],
            "clause": sheet["clause"],
            "flags": [v for v in k["record_parameters"] if v in violations],
        }

        digits = _randomizer(rid, "locators").sample(range(1000, 10000), len(slips))
        index_map = {f"D.{j}": f"RP-{v}" for j, v in enumerate(digits, 2)}
        assert not any(v in user for v in index_map.values())
        facts[rid] = (style, user, ins, index_map, decision)

    prompts: list[dict] = []
    for st in sorted({v[0] for v in facts.values()}):
        group = [i for i, v in facts.items() if v[0] == st]
        _randomizer(st, "records").shuffle(group)
        for rank, rid in enumerate(group):
            style, source, ins, labels, decision = facts[rid]
            k = keys[rid]
            occupied = set()
            for j, task in enumerate(TASKS):
                draw = _randomizer(rid, task)
                region = (rank + j + int(st == "dev_committee_cards")) % 3
                candidates = [z for z in range(len(ins)) if z not in occupied and 3 * z // len(ins) == region]
                pos = draw.choice(candidates)
                if j < 4:
                    occupied.add(pos)
                page, row = ins[pos]
                code = labels[page]
                face, request, desk, sign = row[0], row[3], row[4], row[7]
                kind = "request" if (rank + j) % 2 == 0 else "desk"
                value = request if kind == "request" else desk

                rp_map_block = ""
                if task in ("navigation", "evidence"):
                    rp_map_block = (
                        "Reading page labels for this copy of the signed register:\n"
                        + "\n".join(f"[{doc}] is {lbl}" for doc, lbl in labels.items())
                        + "\n\n"
                    )

                if task == "navigation":
                    question = f'On which reading page does the signed register list face {face}? Return the RP code in "page".'
                    truth = {"page": code}
                elif task == "direct":
                    if kind == "request":
                        question = f'Copy the request code for face {face} from the signed register. Return only "value".'
                    else:
                        question = f'Which desk does the signed entry for {face} show? Return only "value".'
                    truth = {"value": value}
                elif task == "reverse":
                    question = f'Find request {request} in the signed register and give its face number. Return only "face", including the F and leading zeros.'
                    truth = {"face": face}
                elif task == "evidence":
                    field_phrase = "request code" if kind == "request" else "desk code"
                    question = (
                        f'Copy the {field_phrase} for face {face} and identify the supporting entry. '
                        f'Return "page" (RP code), "face", "value" (the requested entry) and "signer" (the initials in the Signed field).'
                    )
                    truth = {"page": code, "face": face, "value": value, "signer": sign}
                elif task == "missing":
                    while True:
                        miss = draw.choice("ABCDEFGH") + str(draw.randrange(100000)).zfill(5)
                        if miss not in source:
                            break
                    question = (
                        f"Find request {miss} in the signed register and give its unique face number. "
                        f'Return "status" if no unique match exists.'
                    )
                    truth = {"status": "not_found"}
                elif task == "ambiguous":
                    freq = collections.Counter(r[4] for _, r in ins)
                    amb = draw.choice(sorted(d for d, n in freq.items() if n >= 2))
                    question = (
                        f"Find the single unique face assigned to desk {amb} in the signed register. "
                        f'Return "status" if no unique match exists.'
                    )
                    truth = {"status": "ambiguous"}
                else:
                    question = (
                        "Determine the governing_revision, clause, and flags for this archive decision "
                        "from the complete records above."
                    )
                    truth = decision

                if task == "decision":
                    sys_msg = SYSTEM_DECISION
                    user_body = f"{source}\n\n========== End of records ==========\n\n{question}"
                else:
                    sys_msg = SYSTEM_RETRIEVAL
                    user_body = f"{source}\n\n========== End of records ==========\n\n{rp_map_block}{question}"

                user_msg = append_blank_template(user_body, task)
                # Sanity check: verified answer is NEVER leaked into the prompt
                assert js(truth) not in user_msg, f"Answer leaked in {rid} {task}"

                uid = f"D-{_digest(js([rid, task, 'dev-retrieval-v1']))[:16]}"
                prompts.append(
                    {
                        "id": uid,
                        "source_id": rid,
                        "family": k["family_id"],
                        "style": style,
                        "task": task,
                        "expected": truth,
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg},
                        ],
                    }
                )
    assert len(prompts) == 280
    return prompts


def load_peft_adapter_into_decoder(model: Decoder, adapter_dir: Path) -> None:
    """Load a PEFT LoRA adapter (safetensors) into Decoder's LoRA modules (cast to fp32)."""
    state = load_file(adapter_dir / "adapter_model.safetensors", device="cpu")
    params = model.adapter_tensors()
    # PEFT saves keys like 'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight'
    # Decoder expects 'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight'
    # Normalize if PEFT omitted or added a prefix.
    if set(state) != set(params):
        remapped = {}
        for k, v in state.items():
            # Strip '.default' if present (PEFT sometimes inserts adapter name)
            k2 = k.replace(".default.weight", ".weight")
            if k2 in params:
                remapped[k2] = v
            elif "base_model.model." + k2 in params:
                remapped["base_model.model." + k2] = v
            else:
                raise ValueError(f"Unmapped adapter key: {k}")
        state = remapped
    assert set(state) == set(params), f"Key mismatch: {len(state)} vs {len(params)}"
    with torch.no_grad():
        for name, param in params.items():
            t = state[name].to(dtype=torch.float32)
            assert param.shape == t.shape and torch.isfinite(t).all(), f"Bad tensor {name}"
            param.copy_(t)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default=None, help="Optional PEFT adapter directory")
    parser.add_argument("--out-csv", type=str, required=True, help="Output CSV path")
    parser.add_argument("--out-raw", type=str, required=True, help="Private raw completions JSONL path")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=1536)
    args = parser.parse_args()

    t0 = time.time()
    prompts = build_dev_280()
    tok = Tokenizer.from_file(str(HF_BASE / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    eos = (151645, 151643)

    encoded = []
    for p in prompts:
        chat = serialize_chat(p["messages"])
        ids = tok.encode(chat, add_special_tokens=False).ids
        assert len(ids) + args.max_new <= 32768, f"Prompt {p['id']} too long: {len(ids)}"
        encoded.append(ids)

    max_len = max(len(x) for x in encoded)
    print(f"Built {len(prompts)} dev prompts. Prompt tokens: min={min(len(x) for x in encoded)}, max={max_len}, total={sum(len(x) for x in encoded)}", flush=True)

    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model = Decoder.pinned(HF_BASE, device)
    model.eval().requires_grad_(False)

    if args.adapter:
        adapter_path = Path(args.adapter)
        load_peft_adapter_into_decoder(model, adapter_path)
        print(f"Loaded LoRA adapter from {adapter_path}", flush=True)
    else:
        def _base_only(self, x, dropout):
            return torch.nn.functional.linear(x, self.weight, self.bias)
        LoRA.forward = _base_only
        print("Running base-only Qwen2.5-3B-Instruct (no adapter)", flush=True)

    gen = Generator(model, args.batch_size, 1, max_len, args.max_new, fast=True, use_graph=True)

    raw_path = Path(args.out_raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Support resume if interrupted
    done_map: dict[str, dict] = {}
    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_map[rec["id"]] = rec
        print(f"Resuming: {len(done_map)}/{len(prompts)} already completed", flush=True)

    with raw_path.open("a", encoding="utf-8") as rf:
        for start in range(0, len(prompts), args.batch_size):
            batch_prompts = prompts[start : start + args.batch_size]
            if all(p["id"] in done_map for p in batch_prompts):
                continue
            batch_ids = [
                torch.tensor(encoded[start + j], device=device, dtype=torch.long)
                for j in range(len(batch_prompts))
            ]
            outputs = gen.generate(batch_ids, temperature=0.0, rng=None, eos=eos, profile=True)
            for j, (p, out) in enumerate(zip(batch_prompts, outputs, strict=True)):
                ids_out = out.ids
                if out.finish == "stop" and ids_out and ids_out[-1] in eos:
                    visible_ids = ids_out[:-1]
                    stop_reason = "stop"
                else:
                    visible_ids = ids_out
                    stop_reason = "length" if out.finish == "length" else "stop"
                text = tok.decode(visible_ids, skip_special_tokens=False)
                sc = score_reply(text, stop_reason, p["task"], p["expected"])
                rec = {
                    "id": p["id"],
                    "task": p["task"],
                    "style": p["style"],
                    "family": p["family"],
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
                done_map[p["id"]] = rec
            elapsed = time.time() - t0
            done_n = min(start + args.batch_size, len(prompts))
            print(
                f"[{done_n:3d}/{len(prompts)}] elapsed={elapsed/60:.1f}m "
                f"prefill={gen.timings['prefill_s']:.2f}s decode={gen.timings['decode_s']:.2f}s "
                f"peak_MiB={torch.cuda.max_memory_reserved()//(2**20)}",
                flush=True,
            )

    # Write non-private CSV
    ordered = [done_map[p["id"]] for p in prompts]
    fieldnames = [
        "id", "task", "style", "family", "prompt_tokens", "gen_tokens",
        "stop", "structure", "exact", "all_literals", "bucket", "issue",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fieldnames)
        w.writeheader()
        for r in ordered:
            w.writerow({k: r[k] for k in fieldnames})

    # Print compact 7-row Markdown table
    print("\n## Dev Retrieval Summary (N = 280)")
    print("| Task | N | exact_pass | format_only_fail | content_fail | both_fail | Exact % |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    totals = collections.Counter()
    for task in TASKS:
        sub = [r for r in ordered if r["task"] == task]
        c = collections.Counter(r["bucket"] for r in sub)
        for k, v in c.items():
            totals[k] += v
        pct = 100.0 * c["exact_pass"] / len(sub)
        print(
            f"| {task} | {len(sub)} | {c['exact_pass']} | {c['format_only_fail']} | "
            f"{c['content_fail']} | {c['both_fail']} | {pct:.1f}% |"
        )
    tot_n = len(ordered)
    print(
        f"| **Total** | **{tot_n}** | **{totals['exact_pass']}** | **{totals['format_only_fail']}** | "
        f"**{totals['content_fail']}** | **{totals['both_fail']}** | **{100.0*totals['exact_pass']/tot_n:.1f}%** |"
    )

    # Print 10 short example failure descriptions (no private record text)
    print("\n## Sample Failure Modes (10 anonymized examples)")
    shown = 0
    seen_pairs = set()
    for r in ordered:
        if r["bucket"] == "exact_pass":
            continue
        key = (r["task"], r["bucket"], r["issue"])
        if key in seen_pairs and shown < 7:
            continue
        seen_pairs.add(key)
        snippet = r["raw_reply"].replace("\n", " ")[:120]
        print(f"- [{r['task']} | {r['bucket']} | issue={r['issue']} | gen_tok={r['gen_tokens']}]: len={len(r['raw_reply'])} chars, preview={snippet!r}")
        shown += 1
        if shown >= 10:
            break


if __name__ == "__main__":
    main()
