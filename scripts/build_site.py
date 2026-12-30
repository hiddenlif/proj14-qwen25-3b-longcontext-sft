#!/usr/bin/env python3
"""Build the static GitHub Pages report (docs/index.html) for
proj14-qwen25-3b-longcontext-sft directly from results/final_test_stats.json
and results/step2_train_log.json (zero invented numbers, zero em dashes).
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen2.5-3B Long-Context QLoRA SFT: Public Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Source+Sans+3:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&display=swap" rel="stylesheet">
<style>
  :root {
    --page: #F7F4EC;
    --surface: #FFFDF8;
    --surface-alt: #F1EDE2;
    --rule: #D6CFC0;
    --rule-strong: #232923;
    --ink: #232923;
    --muted: #586157;
    --primary: #145D50;
    --primary-tint: #E7F2EF;
    --rust: #934229;
    --rust-tint: #F8ECE7;
    --success: #24623B;
    --error: #A13329;
    --error-tint: #FCECEA;

    --insp-bg: #14191F;
    --insp-surface: #1C242D;
    --insp-rule: #2E3A47;
    --insp-ink: #E9EFF3;
    --insp-muted: #B0BFCA;
    --insp-cyan: #82D4E9;
    --insp-apricot: #F5BB8A;
    --insp-ok: #88DCA7;
    --insp-err: #FF9D98;

    --font-serif: "Source Serif 4", Georgia, serif;
    --font-sans: "Source Sans 3", -apple-system, sans-serif;
    --font-mono: "IBM Plex Mono", ui-monospace, monospace;
    --font-code: "JetBrains Mono", "IBM Plex Mono", monospace;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body { margin: 0; background: var(--page); color: var(--ink); font-family: var(--font-sans); font-size: 17px; line-height: 1.62; -webkit-font-smoothing: antialiased; }
  a { color: var(--primary); text-decoration: none; border-bottom: 1px solid rgba(20,93,80,0.3); }
  a:hover { border-bottom-color: var(--primary); }

  .topbar { border-bottom: 1px solid var(--rule); background: var(--surface); position: sticky; top: 0; z-index: 30; }
  .topbar-inner { max-width: 1180px; margin: 0 auto; padding: 0.7rem 1.5rem; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem; font-size: 0.85rem; }
  .brand { font-family: var(--font-mono); font-weight: 600; color: var(--ink); border: none; }
  .brand span { color: var(--primary); }
  .nav-links { display: flex; flex-wrap: wrap; gap: 1.1rem; }
  .nav-links a { color: var(--muted); border: none; font-weight: 500; }
  .nav-links a:hover { color: var(--primary); }

  .wrap { max-width: 1180px; margin: 0 auto; padding: 2.2rem 1.5rem 5rem; }
  .meta-band { border-top: 2px solid var(--rule-strong); border-bottom: 1px solid var(--rule); display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: var(--surface); margin-bottom: 2rem; }
  .meta-cell { padding: 0.75rem 1rem; border-right: 1px solid var(--rule); }
  .meta-cell:last-child { border-right: none; }
  .meta-k { font-family: var(--font-mono); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 0.2rem; }
  .meta-v { font-family: var(--font-mono); font-size: 0.82rem; color: var(--ink); }

  .kicker { font-family: var(--font-mono); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--primary); margin-bottom: 0.5rem; }
  h1 { font-family: var(--font-serif); font-size: clamp(2rem, 3.5vw, 2.65rem); line-height: 1.14; font-weight: 600; margin: 0 0 1rem; max-width: 880px; }
  .lede { font-size: 1.08rem; color: var(--muted); max-width: 760px; margin: 0 0 1.5rem; }
  .header-links { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-bottom: 2.2rem; }
  .link-chip { font-family: var(--font-mono); font-size: 0.78rem; padding: 0.35rem 0.65rem; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); }
  .link-chip:hover { border-color: var(--primary); color: var(--primary); }

  .kpi-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-top: 2px solid var(--rule-strong); border-bottom: 1px solid var(--rule); background: var(--surface); margin-bottom: 2.6rem; }
  .kpi { padding: 1.1rem 1.15rem; border-right: 1px solid var(--rule); }
  .kpi:last-child { border-right: none; }
  .kpi-label { font-family: var(--font-mono); font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 0.35rem; }
  .kpi-num { font-family: var(--font-serif); font-size: 2rem; line-height: 1.05; font-weight: 600; }
  .kpi-num.primary { color: var(--primary); }
  .kpi-num.rust { color: var(--rust); }
  .kpi-num.error { color: var(--error); }
  .kpi-sub { font-size: 0.84rem; color: var(--muted); margin-top: 0.35rem; line-height: 1.45; }

  .section-block { margin: 3rem 0; padding-top: 2rem; border-top: 1px solid var(--rule); }
  .sec-tag { font-family: var(--font-mono); font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.07em; color: var(--primary); margin-bottom: 0.35rem; }
  .journal-grid { display: grid; grid-template-columns: minmax(0, 68ch) 240px; gap: 2.5rem; align-items: start; margin-bottom: 1.8rem; }
  .prose h2 { font-family: var(--font-serif); font-size: 1.62rem; line-height: 1.24; font-weight: 600; margin: 0 0 0.75rem; }
  .prose p { margin: 0 0 1rem; }
  .margin-note { border-left: 2px solid var(--rust); padding-left: 0.85rem; font-size: 0.84rem; line-height: 1.5; color: var(--muted); margin-top: 0.35rem; }
  .margin-note .mn-label { font-family: var(--font-mono); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--rust); display: block; margin-bottom: 0.25rem; font-weight: 600; }

  .figure-card { background: var(--surface); border: 1px solid var(--rule); padding: 1.35rem 1.45rem; margin-top: 1rem; }
  .figure-head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 1rem; padding-bottom: 0.9rem; border-bottom: 1px solid var(--rule); margin-bottom: 1.1rem; }
  .figure-title { font-family: var(--font-serif); font-size: 1.2rem; font-weight: 600; margin: 0; }
  .figure-caption { font-size: 0.84rem; color: var(--muted); margin-top: 0.85rem; padding-top: 0.75rem; border-top: 1px solid var(--rule); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem; }

  .seg-group { display: inline-flex; flex-wrap: wrap; border: 1px solid var(--rule); background: var(--page); }
  .seg-btn { border: none; border-right: 1px solid var(--rule); background: transparent; color: var(--muted); font-family: var(--font-mono); font-size: 0.75rem; padding: 0.4rem 0.74rem; cursor: pointer; }
  .seg-btn:last-child { border-right: none; }
  .seg-btn.active { background: var(--primary); color: #FFFFFF; font-weight: 500; }
  .action-btn { font-family: var(--font-mono); font-size: 0.75rem; padding: 0.4rem 0.72rem; border: 1px solid var(--rule-strong); background: var(--surface); color: var(--ink); cursor: pointer; }
  .action-btn:hover { background: var(--ink); color: var(--surface); }

  .table-wrap { overflow-x: auto; }
  table.data-table { width: 100%; border-collapse: collapse; font-size: 0.87rem; }
  table.data-table th { font-family: var(--font-mono); font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); text-align: left; padding: 0.62rem 0.6rem; border-top: 2px solid var(--rule-strong); border-bottom: 1px solid var(--rule-strong); white-space: nowrap; }
  table.data-table th.num, table.data-table td.num { text-align: right; }
  table.data-table td { padding: 0.62rem 0.6rem; border-bottom: 1px solid var(--rule); vertical-align: middle; }
  table.data-table tbody tr:hover { background: var(--page); }
  table.data-table tbody tr.clickable { cursor: pointer; }
  .mono { font-family: var(--font-mono); font-size: 0.81rem; }
  .tag { display: inline-block; font-family: var(--font-mono); font-size: 0.68rem; padding: 0.12rem 0.42rem; border: 1px solid var(--rust); color: var(--rust); background: var(--rust-tint); margin-left: 0.35rem; }
  .tag.ok { border-color: var(--success); color: var(--success); background: var(--primary-tint); }
  .tag.err { border-color: var(--error); color: var(--error); background: var(--error-tint); }

  .backdrop { position: fixed; inset: 0; background: rgba(20,25,31,0.45); z-index: 60; display: none; }
  .backdrop.open { display: block; }
  .drawer { position: fixed; top: 0; right: 0; bottom: 0; width: min(560px, 100vw); background: var(--insp-bg); color: var(--insp-ink); border-left: 1px solid var(--insp-rule); z-index: 70; display: none; flex-direction: column; box-shadow: -12px 0 36px rgba(0,0,0,0.35); }
  .drawer.open { display: flex; }
  .drawer-head { padding: 1rem 1.25rem; border-bottom: 1px solid var(--insp-rule); background: var(--insp-surface); display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
  .drawer-body { flex: 1; overflow-y: auto; padding: 1.15rem 1.25rem 2rem; font-size: 0.86rem; }
  .insp-card { background: var(--insp-surface); border: 1px solid var(--insp-rule); padding: 0.85rem 1rem; margin-bottom: 0.85rem; }
  .insp-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; margin-top: 0.5rem; }
  .insp-kv { background: var(--insp-bg); border: 1px solid var(--insp-rule); padding: 0.5rem 0.65rem; }

  footer { margin-top: 3.5rem; padding-top: 1.25rem; border-top: 2px solid var(--rule-strong); font-family: var(--font-mono); font-size: 0.76rem; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.75rem; }

  @media (max-width: 960px) {
    .journal-grid, .insp-grid { grid-template-columns: 1fr; }
    .meta-band, .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#top">proj14-qwen25-3b-longcontext-sft <span>/ public report</span></a>
    <nav class="nav-links">
      <a href="#overall">1. Overall results</a>
      <a href="#slices">2. By task, layout, and control</a>
      <a href="#training">3. 16 GB training curve</a>
      <a href="#errors">4. Failure analysis</a>
      <a href="https://hiddenlif.github.io/">Portfolio index</a>
      <a href="https://github.com/hiddenlif/proj14-qwen25-3b-longcontext-sft" target="_blank" rel="noopener">GitHub repo ↗</a>
    </nav>
  </div>
</header>

<main class="wrap" id="top">
  <section class="meta-band">
    <div class="meta-cell">
      <div class="meta-k">Base model</div>
      <div class="meta-v">Qwen2.5-3B-Instruct (rev aa8e7253)</div>
    </div>
    <div class="meta-cell">
      <div class="meta-k">Frozen test split</div>
      <div class="meta-v">740 prompts · 40 unseen office families</div>
    </div>
    <div class="meta-cell">
      <div class="meta-k">Prompt length</div>
      <div class="meta-v">15,117 to 24,619 tokens (7 full docs)</div>
    </div>
    <div class="meta-cell">
      <div class="meta-k">Hardware &amp; spend</div>
      <div class="meta-v">1x RTX 5060 Ti 16 GB · 10.37 GB peak · $0</div>
    </div>
  </section>

  <div class="kicker">Long-Context Supervised Fine-Tuning &amp; Retrieval Evaluation</div>
  <h1>Training Qwen2.5-3B on 15k to 25k token multi-document retrieval within 10.37 GB of GPU memory</h1>
  <p class="lede">
    Every test prompt contains seven complete archive documents intact (15,117 to 24,619 input tokens) and is graded by a frozen deterministic scorer backed by 111 synthetic unit tests. We first checked whether the 4.3% baseline failed on JSON formatting alone, then trained a 4-bit QLoRA adapter on 352 isolated training examples (44 families) using sliced-logit loss so 24.7k-token sequences fit cleanly on a 16 GB consumer GPU.
  </p>
  <div class="header-links">
    <a class="link-chip" href="https://github.com/hiddenlif/proj14-qwen25-3b-longcontext-sft/blob/main/README.md" target="_blank" rel="noopener">README.md ↗</a>
    <a class="link-chip" href="https://github.com/hiddenlif/proj14-qwen25-3b-longcontext-sft/blob/main/results/final_test_stats.json" target="_blank" rel="noopener">final_test_stats.json ↗</a>
    <a class="link-chip" href="https://github.com/hiddenlif/proj14-qwen25-3b-longcontext-sft/blob/main/scripts/train_qlora_sft.py" target="_blank" rel="noopener">train_qlora_sft.py ↗</a>
  </div>

  <section class="kpi-strip">
    <div class="kpi">
      <div class="kpi-label">Frozen test pass rate (N = 740)</div>
      <div class="kpi-num primary">72.0%</div>
      <div class="kpi-sub">533 of 740 exact passes, up from 32 of 740 (4.3%) untuned and 103 of 740 (13.9%) with a blank template.</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">SFT gain over blank template</div>
      <div class="kpi-num primary">+58.11 pp</div>
      <div class="kpi-sub">95% family-clustered CI [+54.21, +62.11], exact McNemar p = 4.30e-123 (434 gained, 4 lost).</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Non-abstention retrieval (N = 660)</div>
      <div class="kpi-num primary">80.8%</div>
      <div class="kpi-sub">533 of 660 exact with 0 format-only errors, including 80.6% (145/180) on counterfactual controls.</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Untrained abstention controls</div>
      <div class="kpi-num error">0 / 80</div>
      <div class="kpi-sub">All 80 failures in Condition 2 came from absent (0/40) and ambiguous (0/40) controls primed by the blank template.</div>
    </div>
  </section>

  <!-- SECTION 1: Overall 3-Condition Comparison -->
  <section class="section-block" id="overall">
    <div class="sec-tag">Section 01 · Three-condition comparison on the frozen test split</div>
    <div class="journal-grid">
      <div class="prose">
        <h2>Separating JSON formatting gains from supervised retrieval gains</h2>
        <p>
          Before training, we ran two quick checks on 280 separate development prompts (8 families). Adding a blank JSON template fixed formatting (278 of 280 structurally valid, 0 format-only errors), yet exact match on the four core retrieval skills stayed at 3 of 160 (1.9%). That ruled out pure formatting error and justified supervised fine-tuning.
        </p>
        <p>
          On the held-out 740-prompt test split (40 unseen office families, evaluated once after picking Epoch 2 on dev), adding the blank template alone raised exact pass from 32 to 103 (+9.59 percentage points). Adding Epoch 2 QLoRA weights raised exact pass to 533 of 740 (+58.11 percentage points above the template alone, 434 prompts gained vs. 4 lost).
        </p>
      </div>
      <aside class="margin-note">
        <span class="mn-label">Why cluster bootstrap?</span>
        Prompts from the same office family share source documents. Resampling all 40 office families together (10,000 resamples) avoids treating correlated prompts as independent draws.
      </aside>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <div>
          <h3 class="figure-title">Overall results on 740 frozen test prompts (40 unseen office families)</h3>
          <div class="mono" style="color:var(--muted); margin-top:0.2rem;">Greedy decoding · 32,768 context window · 4 mutually exclusive score buckets</div>
        </div>
        <button class="action-btn" id="overall-export">Download CSV</button>
      </div>
      <div class="table-wrap" id="overall-table"></div>
      <div class="figure-caption">
        <span>All 80 both_fail rows in Condition 2 are the 40 absent and 40 ambiguous controls where the model emitted a face ID instead of not_found or ambiguous.</span>
        <span class="mono">Source: results/final_test_stats.json</span>
      </div>
    </div>
  </section>

  <!-- SECTION 2: Interactive Slice Explorer -->
  <section class="section-block" id="slices">
    <div class="sec-tag">Section 02 · Breakdown by task, unseen layout, and counterfactual control</div>
    <div class="journal-grid">
      <div class="prose">
        <h2>Transfer to two unseen document layouts and five counterfactual edits</h2>
        <p>
          Training used only Layout A (Original table). On the held-out test set, the Epoch 2 QLoRA model transferred to two completely unseen layouts: Layout E (Transposed table, 64.1% overall and 74.4% excluding abstention) and Layout F (Written log, 73.5% overall and 85.2% excluding abstention). Across five counterfactual edits that moved or swapped records, exact match reached 145 of 180 (80.6%), showing genuine in-context lookup rather than memorization.
        </p>
      </div>
      <aside class="margin-note">
        <span class="mn-label">Click any slice row</span>
        Clicking any row opens the dark detail drawer with discordant McNemar pair counts (gained vs. lost), 4-bucket error counts, and both Cond 2 vs. Cond 1 and Cond 2 vs. Cond 0 intervals.
      </aside>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <div>
          <h3 class="figure-title" id="slice-title">Results by retrieval task (N = 740)</h3>
          <div class="mono" style="color:var(--muted); margin-top:0.2rem;">Horizontal bar shows 95% family-clustered CI for the QLoRA gain over blank template alone (Cond 2 vs. Cond 1)</div>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:0.5rem;">
          <div class="seg-group" id="slice-tabs">
            <button class="seg-btn active" data-st="by_task">By task (4)</button>
            <button class="seg-btn" data-st="by_style">By layout (3)</button>
            <button class="seg-btn" data-st="by_control">By control (8)</button>
          </div>
          <button class="action-btn" id="slice-export">Download CSV</button>
        </div>
      </div>
      <div class="table-wrap" id="slice-table"></div>
    </div>
  </section>

  <!-- SECTION 3: 16 GB Sliced-Logit Training Curve -->
  <section class="section-block" id="training">
    <div class="sec-tag">Section 03 · 16 GB long-context QLoRA engineering</div>
    <div class="journal-grid">
      <div class="prose">
        <h2>Slicing shifted hidden states before lm_head kept peak VRAM at 10.37 GB</h2>
        <p>
          Standard language-model training computes full vocabulary logits (<code>151,936</code> tokens) across every input position. On an 18,527-token prompt, that single FP32 logit tensor takes roughly 11.3 GB and crashes immediately on a 16 GB GPU.
        </p>
        <p>
          Instead, <code>scripts/train_qlora_sft.py</code> runs the transformer backbone only, masks 100% of prompt tokens with <code>labels = -100</code> (verified by a canary-token unit test), and slices shifted hidden states strictly to the 8 to 34 assistant target tokens before calling <code>lm_head</code>. Across 2 epochs (88 optimizer steps, 211.8 minutes) and sequences up to 24,680 tokens, peak GPU memory stayed at <strong>10.37 GB</strong> with zero out-of-memory failures.
        </p>
      </div>
      <aside class="margin-note">
        <span class="mn-label">Canary gradient check</span>
        <code>tests/test_loss_masking.py</code> inserts a canary token into the document block and asserts that 100% of prompt tokens carry <code>label = -100</code> and receive zero direct <code>lm_head</code> loss gradient.
      </aside>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <div>
          <h3 class="figure-title">Training loss and peak VRAM across 88 optimizer steps (2 epochs, 352 examples)</h3>
          <div class="mono" style="color:var(--muted); margin-top:0.2rem;" id="curve-readout">Move over or click any point on the chart to inspect exact step loss, learning rate, and peak VRAM</div>
        </div>
        <span class="tag ok">Peak VRAM: 10.37 GB / 16.0 GB · 0 OOMs</span>
      </div>
      <div style="overflow-x:auto;" id="curve-svg-wrap"></div>
      <div class="figure-caption">
        <span>Epoch 1 finished at step 44 (dev exact 138/280 = 49.3%); Epoch 2 finished at step 88 (dev exact 161/280 = 57.5%, selected for frozen test).</span>
        <span class="mono">Source: results/step2_train_log.json</span>
      </div>
    </div>
  </section>

  <!-- SECTION 4: Honest Failure Analysis & Chart -->
  <section class="section-block" id="errors">
    <div class="sec-tag">Section 04 · Failure modes and next fixes</div>
    <div class="journal-grid">
      <div class="prose">
        <h2>Two concrete failure modes that remain open</h2>
        <p>
          <strong>1. Template-induced abstention collapse (0 of 80 on absent and ambiguous controls):</strong> Every single <code>both_fail</code> error in Condition 2 came from the 40 absent and 40 ambiguous reverse-lookup controls (down from 13 of 40 on absent in Condition 0). Two causes stacked: the 352 training examples included zero <code>not_found</code> or <code>ambiguous</code> demonstrations, and all 200 reverse prompts received the blank template <code>{"face":""}</code> so the prompt would not leak whether the answer was missing. That primed both Condition 1 (0/80) and Condition 2 (0/80) to emit a face ID instead of switching to <code>{"status":"not_found"}</code>. Fix: include balanced negative examples in training and use a schema-neutral reverse prompt.
        </p>
        <p>
          <strong>2. Multi-rule archive decisions (0 of 40 on dev):</strong> Single-pass retrieval fine-tuning did not transfer to cross-document threshold reconciliation on the 40 dev decision prompts. That step requires tool-assisted verification or decision-level supervision on a larger model.
        </p>
      </div>
      <aside class="margin-note">
        <span class="mn-label">Saved figure</span>
        Below is the committed 3-condition summary chart from <code>docs/results_comparison.png</code>.
      </aside>
    </div>

    <div class="figure-card">
      <img src="results_comparison.png" alt="3-condition frozen test comparison chart" style="width:100%; height:auto; display:block; border:1px solid var(--rule); background:#FFFFFF;">
      <div class="figure-caption">
        <span>Committed 3-condition comparison chart (Cond 0 untuned, Cond 1 blank template, Cond 2 Epoch 2 QLoRA SFT).</span>
        <span class="mono">docs/results_comparison.png</span>
      </div>
    </div>
  </section>

  <footer>
    <span>proj14-qwen25-3b-longcontext-sft · Built by scripts/build_site.py</span>
    <span>111 frozen scorer tests + canary loss-masking test passing · $0 cloud spend</span>
  </footer>
</main>

<div class="backdrop" id="backdrop"></div>
<aside class="drawer" id="drawer" role="dialog" aria-modal="true">
  <div class="drawer-head">
    <div>
      <div class="mono" style="color:var(--insp-cyan); font-size:0.71rem;" id="d-eyebrow">SLICE DETAIL</div>
      <div style="font-weight:600; font-size:1.05rem; margin-top:0.2rem;" id="d-title">Slice</div>
      <div class="mono" style="color:var(--insp-muted); font-size:0.74rem; margin-top:0.2rem;" id="d-sub"></div>
    </div>
    <button class="action-btn" style="background:var(--insp-bg); color:var(--insp-ink); border-color:var(--insp-rule);" id="d-close">Esc · Close ×</button>
  </div>
  <div class="drawer-body" id="d-body"></div>
</aside>

<script>
const STATS = __STATS_JSON__;
const TRAIN_LOG = __TRAIN_LOG_JSON__;

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function fmtP(p) {
  if (p === null || p === undefined) return "n/a";
  if (p < 1e-4) return p.toExponential(2);
  return p.toFixed(4);
}

function ciDeltaSvg(delta, lo, hi) {
  // scale -20 to +100 pp
  const toX = v => (Math.max(-20, Math.min(100, v)) + 20) / 120 * 150 + 8;
  const x0 = toX(0);
  const col = lo > 0 ? "#145D50" : (hi < 0 ? "#A13329" : "#934229");
  return `
    <svg width="168" height="22" viewBox="0 0 168 22">
      <line x1="8" y1="11" x2="158" y2="11" stroke="#D6CFC0" stroke-width="1.5"/>
      <line x1="${x0.toFixed(1)}" y1="4" x2="${x0.toFixed(1)}" y2="18" stroke="#586157" stroke-dasharray="2,2"/>
      <line x1="${toX(lo).toFixed(1)}" y1="11" x2="${toX(hi).toFixed(1)}" y2="11" stroke="${col}" stroke-width="3"/>
      <circle cx="${toX(delta).toFixed(1)}" cy="11" r="3.8" fill="${col}"/>
    </svg>
    <div class="mono" style="font-size:0.7rem; color:#586157;">[${lo >= 0 ? '+' : ''}${lo.toFixed(1)}, ${hi >= 0 ? '+' : ''}${hi.toFixed(1)}] pp</div>
  `;
}

function downloadCsv(filename, rows) {
  const csv = rows.map(r => r.map(v => `"${String(v ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

const SLICE_LABELS = {
  navigation: "Task: navigation (locate reading page)",
  direct: "Task: direct (request/desk for face)",
  reverse: "Task: reverse (face for request; incl. 80 abstention)",
  evidence: "Task: evidence (page + face + value + signer)",
  A: "Layout A: Original table (seen in training)",
  E: "Layout E: Transposed table (unseen in training)",
  F: "Layout F: Written log (unseen in training)",
  main: "Control: main (core retrieval)",
  relocate: "Control: relocate (counterfactual)",
  position: "Control: position (counterfactual)",
  substitute: "Control: substitute (counterfactual)",
  switch: "Control: switch (counterfactual)",
  desk_substitution: "Control: desk substitution (counterfactual)",
  absent: "Control: absent (untrained abstention)",
  ambiguous: "Control: ambiguous (untrained abstention)",
};

function renderOverall() {
  const o = STATS.overall;
  const conds = [
    { name: "Cond 0: Untuned + original prompt", st: o.cond0, cmp: null },
    { name: "Cond 1: Untuned + blank JSON template", st: o.cond1, cmp: o.cond1_vs_0 },
    { name: "Cond 2: QLoRA SFT (Epoch 2) + blank template", st: o.cond2, cmp: o.cond2_vs_0 },
  ];
  const tbody = conds.map(c => `
    <tr>
      <td><strong>${esc(c.name)}</strong></td>
      <td class="mono num"><strong>${c.st.exact_pass}/${c.st.n} (${c.st.exact_pct.toFixed(1)}%)</strong></td>
      <td class="mono num">${c.st.format_only_fail}</td>
      <td class="mono num">${c.st.content_fail}</td>
      <td class="mono num">${c.st.both_fail}</td>
      <td class="mono num">${c.cmp ? `+${c.cmp.delta_pp.toFixed(2)} pp [${c.cmp.ci_95_low_pp.toFixed(2)}, ${c.cmp.ci_95_high_pp.toFixed(2)}]` : "baseline"}</td>
      <td class="mono num">${c.cmp ? fmtP(c.cmp.mcnemar_p) : "n/a"}</td>
    </tr>
  `).join("");
  document.getElementById("overall-table").innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Condition (N = 740)</th>
          <th class="num">Exact pass</th>
          <th class="num">Format fail only</th>
          <th class="num">Content fail</th>
          <th class="num">Both fail</th>
          <th class="num">Delta vs. Cond 0 (95% cluster CI)</th>
          <th class="num">Exact McNemar p</th>
        </tr>
      </thead>
      <tbody>${tbody}</tbody>
    </table>
  `;
}

let activeSliceTab = "by_task";
let sliceCsv = [];

function renderSlices() {
  const grp = STATS[activeSliceTab];
  const titleMap = {
    by_task: "Results by retrieval task (4 tasks, N = 740)",
    by_style: "Results by document layout (Layout A seen; Layouts E and F unseen in training)",
    by_control: "Results by core, counterfactual, and abstention control (8 controls)",
  };
  document.getElementById("slice-title").textContent = titleMap[activeSliceTab];
  sliceCsv = [["slice", "n", "cond0_exact", "cond1_exact", "cond2_exact", "cond2_vs_1_delta_pp", "ci_lo", "ci_hi", "mcnemar_p"]];

  const tbody = Object.entries(grp).map(([k, v]) => {
    const c0 = v.cond0, c1 = v.cond1, c2 = v.cond2, d21 = v.cond2_vs_1;
    sliceCsv.push([k, c2.n, c0.exact_pass, c1.exact_pass, c2.exact_pass, d21.delta_pp, d21.ci_95_low_pp, d21.ci_95_high_pp, d21.mcnemar_p]);
    const tag = (k === "absent" || k === "ambiguous")
      ? '<span class="tag err">Untrained abstention</span>'
      : (k === "E" || k === "F" ? '<span class="tag ok">Unseen layout</span>' : '');
    return `
      <tr class="clickable" data-skey="${esc(k)}">
        <td><strong>${esc(SLICE_LABELS[k] || k)}</strong>${tag}</td>
        <td class="mono num">${c2.n}</td>
        <td class="mono num">${c0.exact_pass}/${c0.n} (${c0.exact_pct.toFixed(1)}%)</td>
        <td class="mono num">${c1.exact_pass}/${c1.n} (${c1.exact_pct.toFixed(1)}%)</td>
        <td class="mono num"><strong>${c2.exact_pass}/${c2.n} (${c2.exact_pct.toFixed(1)}%)</strong></td>
        <td class="mono num" style="color:${d21.delta_pp > 0 ? 'var(--primary)' : 'var(--rust)'}; font-weight:600;">${d21.delta_pp >= 0 ? '+' : ''}${d21.delta_pp.toFixed(1)} pp</td>
        <td>${ciDeltaSvg(d21.delta_pp, d21.ci_95_low_pp, d21.ci_95_high_pp)}</td>
        <td class="mono" style="color:var(--primary); font-weight:600;">Inspect →</td>
      </tr>
    `;
  }).join("");

  document.getElementById("slice-table").innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Slice</th>
          <th class="num">N</th>
          <th class="num">Cond 0 (Untuned)</th>
          <th class="num">Cond 1 (+ Template)</th>
          <th class="num">Cond 2 (+ QLoRA)</th>
          <th class="num">SFT gain (C2 vs C1)</th>
          <th>95% cluster CI</th>
          <th></th>
        </tr>
      </thead>
      <tbody>${tbody}</tbody>
    </table>
  `;
}

function renderCurve() {
  const hist = TRAIN_LOG.history;
  const W = 940, H = 250, padL = 54, padR = 24, padT = 20, padB = 34;
  const maxStep = hist[hist.length - 1].step;
  const maxLoss = Math.max(...hist.map(h => h.loss), 1.0);
  const toX = s => padL + ((s - 1) / Math.max(1, maxStep - 1)) * (W - padL - padR);
  const toY = l => padT + (1 - Math.min(maxLoss, l) / maxLoss) * (H - padT - padB);

  const pts = hist.map(h => `${toX(h.step).toFixed(1)},${toY(h.loss).toFixed(1)}`).join(" ");
  const ep2X = toX(44.5).toFixed(1);
  const dots = hist.map((h, i) => `
    <circle cx="${toX(h.step).toFixed(1)}" cy="${toY(h.loss).toFixed(1)}" r="3.4" fill="#145D50" opacity="0.85" class="step-dot" data-idx="${i}" style="cursor:pointer;"/>
  `).join("");

  document.getElementById("curve-svg-wrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%; min-width:680px; height:auto;">
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FFFDF8" stroke="#D6CFC0"/>
      <line x1="${ep2X}" y1="${padT}" x2="${ep2X}" y2="${H-padB}" stroke="#934229" stroke-dasharray="4,3"/>
      <text x="${Number(ep2X)+6}" y="${padT+14}" font-family="IBM Plex Mono" font-size="10.5" fill="#934229">Epoch 2 starts (step 45)</text>
      <polyline fill="none" stroke="#145D50" stroke-width="2" points="${pts}"/>
      ${dots}
      <text x="10" y="${padT+10}" font-family="IBM Plex Mono" font-size="10" fill="#586157">${maxLoss.toFixed(2)}</text>
      <text x="10" y="${H-padB}" font-family="IBM Plex Mono" font-size="10" fill="#586157">0.00</text>
      <text x="${padL}" y="${H-10}" font-family="IBM Plex Mono" font-size="10" fill="#586157">Step 1</text>
      <text x="${toX(44).toFixed(1)}" y="${H-10}" font-family="IBM Plex Mono" font-size="10" fill="#586157">Step 44</text>
      <text x="${toX(88)-40}" y="${H-10}" font-family="IBM Plex Mono" font-size="10" fill="#586157">Step 88</text>
    </svg>
  `;
  document.querySelectorAll(".step-dot").forEach(dot => {
    const show = () => {
      const h = hist[Number(dot.dataset.idx)];
      document.getElementById("curve-readout").textContent =
        `Epoch ${h.epoch}, step ${h.step}/88: loss = ${h.loss.toFixed(5)}, lr = ${h.lr.toExponential(2)}, grad_norm = ${h.grad_norm.toFixed(3)}, peak VRAM = ${h.peak_vram_gb.toFixed(2)} GB`;
    };
    dot.addEventListener("mouseenter", show);
    dot.addEventListener("click", show);
  });
}

function openSliceDrawer(key) {
  const v = STATS[activeSliceTab][key];
  const d21 = v.cond2_vs_1, d20 = v.cond2_vs_0;
  document.getElementById("d-eyebrow").textContent = `FROZEN TEST SLICE · ${activeSliceTab.toUpperCase()}`;
  document.getElementById("d-title").textContent = SLICE_LABELS[key] || key;
  document.getElementById("d-sub").textContent = `N = ${v.cond2.n} prompts across ${d21.n_clusters} unseen office families`;

  document.getElementById("d-body").innerHTML = `
    <div class="insp-card">
      <div class="mono" style="color:var(--insp-cyan); font-size:0.72rem; text-transform:uppercase;">Paired comparison (Cond 2 QLoRA vs. Cond 1 template)</div>
      <div class="insp-grid">
        <div class="insp-kv"><div class="mono" style="color:var(--insp-muted); font-size:0.7rem;">Delta (95% cluster CI)</div><div class="mono" style="font-weight:600; color:var(--insp-ok);">${d21.delta_pp >= 0 ? '+' : ''}${d21.delta_pp.toFixed(2)} pp [${d21.ci_95_low_pp.toFixed(2)}, ${d21.ci_95_high_pp.toFixed(2)}]</div></div>
        <div class="insp-kv"><div class="mono" style="color:var(--insp-muted); font-size:0.7rem;">Exact McNemar p</div><div class="mono">${fmtP(d21.mcnemar_p)}</div></div>
        <div class="insp-kv"><div class="mono" style="color:var(--insp-muted); font-size:0.7rem;">Prompts gained (b)</div><div class="mono" style="color:var(--insp-ok);">${d21.mcnemar_b_gain}</div></div>
        <div class="insp-kv"><div class="mono" style="color:var(--insp-muted); font-size:0.7rem;">Prompts lost (c)</div><div class="mono" style="color:var(--insp-apricot);">${d21.mcnemar_c_loss}</div></div>
      </div>
    </div>
    <div class="insp-card">
      <div class="mono" style="color:var(--insp-apricot); font-size:0.72rem; text-transform:uppercase;">4-bucket breakdown across conditions</div>
      <div class="insp-grid">
        ${[["Cond 0 (Untuned)", v.cond0], ["Cond 1 (+ Template)", v.cond1], ["Cond 2 (+ QLoRA)", v.cond2]].map(([lbl, c]) => `
          <div class="insp-kv" style="grid-column: span 2;">
            <div class="mono" style="color:var(--insp-cyan); font-size:0.72rem;">${lbl}</div>
            <div class="mono" style="margin-top:0.2rem;">Exact: ${c.exact_pass}/${c.n} (${c.exact_pct.toFixed(1)}%) · Format-only: ${c.format_only_fail} · Content: ${c.content_fail} · Both fail: ${c.both_fail}</div>
          </div>
        `).join("")}
      </div>
    </div>
    <div class="insp-card">
      <div class="mono" style="color:var(--insp-cyan); font-size:0.72rem; text-transform:uppercase;">Cond 2 vs. Cond 0 untuned baseline</div>
      <div class="mono" style="margin-top:0.35rem;">Delta: ${d20.delta_pp >= 0 ? '+' : ''}${d20.delta_pp.toFixed(2)} pp [${d20.ci_95_low_pp.toFixed(2)}, ${d20.ci_95_high_pp.toFixed(2)}] · b = ${d20.mcnemar_b_gain}, c = ${d20.mcnemar_c_loss}, p = ${fmtP(d20.mcnemar_p)}</div>
    </div>
  `;
  document.getElementById("backdrop").classList.add("open");
  document.getElementById("drawer").classList.add("open");
}

function closeDrawer() {
  document.getElementById("backdrop").classList.remove("open");
  document.getElementById("drawer").classList.remove("open");
}

document.getElementById("slice-tabs").addEventListener("click", e => {
  const b = e.target.closest("[data-st]"); if (!b) return;
  activeSliceTab = b.dataset.st;
  document.querySelectorAll("#slice-tabs .seg-btn").forEach(x => x.classList.toggle("active", x === b));
  renderSlices();
});
document.getElementById("slice-table").addEventListener("click", e => {
  const tr = e.target.closest("tr[data-skey]");
  if (tr) openSliceDrawer(tr.dataset.skey);
});
document.getElementById("overall-export").addEventListener("click", () => {
  const o = STATS.overall;
  downloadCsv("proj14_overall_740.csv", [
    ["condition", "n", "exact_pass", "exact_pct", "format_only_fail", "content_fail", "both_fail"],
    ["Cond 0", o.cond0.n, o.cond0.exact_pass, o.cond0.exact_pct, o.cond0.format_only_fail, o.cond0.content_fail, o.cond0.both_fail],
    ["Cond 1", o.cond1.n, o.cond1.exact_pass, o.cond1.exact_pct, o.cond1.format_only_fail, o.cond1.content_fail, o.cond1.both_fail],
    ["Cond 2", o.cond2.n, o.cond2.exact_pass, o.cond2.exact_pct, o.cond2.format_only_fail, o.cond2.content_fail, o.cond2.both_fail],
  ]);
});
document.getElementById("slice-export").addEventListener("click", () => downloadCsv(`proj14_${activeSliceTab}.csv`, sliceCsv));
document.getElementById("d-close").addEventListener("click", closeDrawer);
document.getElementById("backdrop").addEventListener("click", closeDrawer);
document.addEventListener("keydown", e => { if (e.key === "Escape") closeDrawer(); });

renderOverall();
renderSlices();
renderCurve();
</script>
</body>
</html>
"""


def main() -> None:
    stats = json.loads((REPO_ROOT / "results" / "final_test_stats.json").read_text(encoding="utf-8"))
    train_log = json.loads((REPO_ROOT / "results" / "step2_train_log.json").read_text(encoding="utf-8"))
    html = (
        HTML_TEMPLATE
        .replace("__STATS_JSON__", json.dumps(stats))
        .replace("__TRAIN_LOG_JSON__", json.dumps(train_log))
    )
    out_path = REPO_ROOT / "docs" / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes).")


if __name__ == "__main__":
    main()
