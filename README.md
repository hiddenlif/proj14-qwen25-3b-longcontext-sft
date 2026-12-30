# Long-Context Archive Retrieval Evaluation & 16 GB QLoRA SFT (`Qwen2.5-3B-Instruct`)

**Live interactive report:** https://hiddenlif.github.io/proj14-qwen25-3b-longcontext-sft/


Evaluating and fine-tuning a small open model (`Qwen/Qwen2.5-3B-Instruct`, revision `aa8e7253...`) on ~18.5k-token, 7-document archive audits on a single consumer 16 GB GPU (NVIDIA RTX 5060 Ti, $0 cloud spend). Every prompt supplies all seven complete documents intact (`15,117`–`24,619` input tokens, `32,768` context window, greedy decoding) and is graded by a frozen deterministic verifier with 111 synthetic unit tests.

---

## 1. Frozen Independent Test Results (`N = 740`, 40 Unseen Office Families)

The frozen independent test set contains **740 prompts** across **40 held-out office families** and **3 register layouts** (`Original table` plus two layouts completely absent from training: `Transposed table` and `Written log`), including 260 counterfactual and abstention controls. It was evaluated once after locking the winning checkpoint on dev.

![3-condition frozen test comparison](docs/results_comparison.png)

### Overall 3-Condition Comparison (`N = 740`)

| Condition | Exact Pass | `format_only_fail` | `content_fail` | `both_fail` | Delta vs Cond 0 (95% Cluster CI) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| **Cond 0:** Untuned + Original Prompt | **32 / 740 (4.3%)** | 62 | 65 | 581 | Baseline | Baseline |
| **Cond 1:** Untuned + Blank Template | **103 / 740 (13.9%)** | 0 | 555 | 82 | `+9.59 pp` `[+6.14, +13.25]` | `8.69e-12` (`b=92, c=21`) |
| **Cond 2:** QLoRA SFT (Epoch 2) + Blank Template | **533 / 740 (72.0%)** | 0 | 127 | 80 | `+67.70 pp` `[+63.97, +71.23]` | `1.52e-132` (`b=515, c=14`) |

- **QLoRA SFT gain over Blank Template alone (`Cond 2 vs Cond 1`):** **`+58.11 pp`**, 95% cluster-bootstrap CI **`[+54.21, +62.11]`** (`10,000` resamples clustered by the 40 office families), exact two-sided McNemar **`p = 4.30e-123`** (`b = 434` gained, `c = 4` lost).

### Breakdown by Task, Layout, and Counterfactual Controls (`N = 740`)

| Slice | N | Cond 0 (Untuned) | Cond 1 (+ Template) | Cond 2 (+ QLoRA SFT) | Cond 2 vs 1 Delta |
|---|---:|---:|---:|---:|---:|
| **Task: `navigation`** (locate reading page) | 120 | 6 / 120 (5.0%) | 47 / 120 (39.2%) | **103 / 120 (85.8%)** | `+46.7 pp` |
| **Task: `direct`** (request/desk for face) | 240 | 0 / 240 (0.0%) | 24 / 240 (10.0%) | **197 / 240 (82.1%)** | `+72.1 pp` |
| **Task: `reverse`** (face for request; incl. 80 absent/ambiguous) | 200 | 13 / 200 (6.5%) | 26 / 200 (13.0%) | **94 / 200 (47.0%)** | `+34.0 pp` |
| **Task: `evidence`** (page + face + value + signer) | 180 | 13 / 180 (7.2%) | 6 / 180 (3.3%) | **139 / 180 (77.2%)** | `+73.9 pp` |
| **Layout `A`:** Original table | 160 | 4 / 160 (2.5%) | 27 / 160 (16.9%) | **134 / 160 (83.8%)** | `+66.9 pp` |
| **Layout `E`:** Transposed table *(unseen)* | 290 | 14 / 290 (4.8%) | 29 / 290 (10.0%) | **186 / 290 (64.1%)** | `+54.1 pp` |
| **Layout `F`:** Written log *(unseen)* | 290 | 14 / 290 (4.8%) | 47 / 290 (16.2%) | **213 / 290 (73.5%)** | `+57.2 pp` |
| **Control: `main`** (core retrieval) | 480 | 14 / 480 (2.9%) | 86 / 480 (17.9%) | **388 / 480 (80.8%)** | `+62.9 pp` |
| **Control: `relocate` / `position` / `substitute` / `switch` / `desk_sub`** | 180 | 5 / 180 (2.8%) | 17 / 180 (9.4%) | **145 / 180 (80.6%)** | `+71.1 pp` |
| **Control: `absent` + `ambiguous`** *(untrained abstention)* | 80 | 13 / 80 (16.3%) | 0 / 80 (0.0%) | **0 / 80 (0.0%)** | `0.0 pp` |

Full paired statistics and 4-bucket breakdowns live in [results/final_test_stats.json](results/final_test_stats.json) and [results/final_test_summary.csv](results/final_test_summary.csv).

---

## 2. Why We Diagnosed Formatting Before Training

Before spending training compute, we ran two fast dev checks on 40 separate development receipts (`280` prompts, 8 families) to test whether the `32 / 740 (4.3%)` baseline was just a JSON formatting problem:
1. When verified answers were supplied directly, adding a blank JSON template raised structural validity to **240 / 240 (100%)** on the 6 non-decision tasks and **40 / 40 (100%)** on archive decisions (eliminating `</answer>` duplication).
2. When answers were withheld on the same 280 dev prompts ([results/step1_dev_retrieval_template.csv](results/step1_dev_retrieval_template.csv)), the blank template held structural validity at **278 / 280 (99.3%)** with **0 format-only failures**, yet exact match on the 4 core retrieval skills remained **3 / 160 (1.9%)**.

This ruled out pure formatting failure and showed that the base 3B model needed supervised retrieval training on long documents.

---

## 3. Engineering & Anti-Leakage Controls

- **Strict Split Isolation:** `352` training demonstrations (88 receipts across 44 training families; 88 each of `navigation`, `direct`, `reverse`, `evidence`) · `40` dev receipts (`280` prompts across 8 families, used to select Epoch 2 `161/280 = 57.5%` over Epoch 1 `138/280 = 49.3%`) · `740` frozen independent test prompts (40 unseen families, evaluated once in Step 3).
- **Frozen Deterministic Verifier:** [src/scorer.py](src/scorer.py) enforces strict JSON parsing (rejecting duplicate keys, NaN/Infinity, extra fields, wrong types, and truncated outputs) and passes all **111 synthetic unit tests** in [tests/test_scorer.py](tests/test_scorer.py).
- **Verified Prompt-Token Loss Masking (`labels = -100`):** [tests/test_loss_masking.py](tests/test_loss_masking.py) injects a canary token into the document block and asserts that 100% of prompt/canary tokens carry `label == -100`, 100% of assistant + EOS tokens carry real IDs, and prompt hidden states receive zero direct `lm_head` loss gradient.
- **16 GB Long-Context QLoRA Engineering:** Standard `lm_head` logits over `18,527`-token sequences (`vocab = 151,936`) require **~11.3 GB** in FP32 alone and OOM immediately on a 16 GB GPU. [scripts/train_qlora_sft.py](scripts/train_qlora_sft.py) runs 4-bit NF4 QLoRA (`r=16`, `alpha=32`, all 7 linear projections, `bfloat16` native gradient checkpointing, SDPA, `PagedAdamW8bit`) through the transformer backbone only and slices shifted hidden states strictly to `shift_labels != -100` (8–34 tokens) before calling `lm_head`. Peak VRAM stayed at **10.37 GB** across all 352 examples (up to `24,680` tokens) with **0 OOMs** across 2 epochs (`88` optimizer steps, `211.8` min).

---

## 4. Honest Error Analysis & What Next

- **What improved sharply:** On the **660 non-abstention test prompts** (main retrieval + all 5 counterfactual perturbations), QLoRA SFT jumped from **19 / 660 (2.9%)** (Cond 0) and **103 / 660 (15.6%)** (Cond 1) to **533 / 660 (80.8%)** with **0 structural errors**. Performance transferred cleanly to both unseen layouts (`74.4%` on non-abstention `Transposed table`, `85.2%` on non-abstention `Written log`) and to counterfactual desk substitutions (`16 / 20 = 80.0%`), showing genuine in-context lookup rather than memorization.
- **Failure Mode 1: Template-induced abstention collapse (`0 / 80` on `absent` + `ambiguous`):** All 80 `both_fail` errors in Condition 2 came from `absent` (`0 / 40`, regressing from `13 / 40` in Condition 0) and `ambiguous` (`0 / 40`). Two causes compounded: (1) the 352 training examples contained zero `not_found` or `ambiguous` demonstrations, and (2) to avoid leaking control status, all 200 `reverse` prompts received the blank template `{"face":""}`, which strongly primed both Condition 1 (`0 / 80`) and Condition 2 (`0 / 80`) to emit a face ID rather than switching schemas to `{"status":"not_found"}` or `{"status":"ambiguous"}`. **Fix:** include balanced `not_found` and `ambiguous` examples in SFT and use a schema-neutral prompt on reverse lookups.
- **Failure Mode 2: Multi-rule archive decisions (`0 / 40` on dev):** Dev `decision` accuracy remained `0 / 40` before and after retrieval SFT. Single-pass 3B retrieval fine-tuning does not transfer to multi-document threshold reconciliation; the next step is tool-assisted lookup/verification or a 7B/14B model trained with decision-level supervision.

---

## 5. Reproducibility

```bash
# 1. Run unit tests (frozen 111-case scorer + canary prompt loss masking)
PYTHONPATH=. pytest -v

# 2. 3-step QLoRA smoke test (checks <14.5 GB VRAM on longest 24.7k-token example)
python scripts/train_qlora_sft.py --smoke-test

# 3. Full 2-epoch 4-bit QLoRA SFT (saves checkpoints/qlora_epoch1 and qlora_epoch2)
python scripts/train_qlora_sft.py --epochs 2 --grad-accum 8 --lr 2e-4 --seed 42

# 4. Dev retrieval baseline & checkpoint selection (N = 280)
python scripts/run_dev_eval.py --batch-size 2 --out-csv results/step1_dev_retrieval_template.csv --out-raw private/step1_dev_completions.jsonl
python scripts/run_dev_eval.py --batch-size 2 --adapter checkpoints/qlora_epoch2 --out-csv results/step2_dev_epoch2.csv --out-raw private/step2_dev_epoch2_completions.jsonl

# 5. Frozen independent test evaluation (N = 740) & paired statistics
python scripts/run_frozen_test.py --batch-size 2 --adapter checkpoints/qlora_epoch2 --out-csv results/step3_test_cond2.csv --out-raw private/step3_cond2_completions.jsonl
python scripts/eval_stats.py
```

See [docs/sample_schema.json](docs/sample_schema.json) for the redacted prompt/response schema. All private source receipts, answer keys, raw completions, and model weights are excluded via `.gitignore`.
