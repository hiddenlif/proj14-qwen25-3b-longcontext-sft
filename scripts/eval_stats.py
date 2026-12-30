"""Rigorous paired statistics and 3-condition comparison chart for Step 3B.

Computes for Condition 0 (untuned, original prompt), Condition 1 (untuned + blank template),
and Condition 2 (winning QLoRA SFT + blank template) on the frozen N=740 independent test set:
  - Exact pass rate (k/740, %) and 4-bucket breakdown overall, by task, and by layout
  - Exact two-sided McNemar test (p-value, discordant pair counts b and c)
  - Paired cluster bootstrap 95% CI (10,000 resamples clustered by office family, N=40)
  - Saves results/final_test_stats.json, results/final_test_summary.csv, docs/results_comparison.png
"""
from __future__ import annotations

import collections
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.scorer import score_reply  # noqa: E402

COND0_SCORES = Path(os.environ.get("COND0_SCORES_PATH", str(REPO_ROOT / "private" / "baseline" / "scores.jsonl")))
COND0_RESPONSES = Path(os.environ.get("COND0_RESPONSES_PATH", str(REPO_ROOT / "private" / "baseline" / "responses.jsonl")))
TEST_PAIRING = Path(os.environ.get("TEST_PAIRING_PATH", str(REPO_ROOT / "private" / "test" / "pairing.jsonl")))
TEST_REFERENCE = Path(os.environ.get("TEST_REFERENCE_PATH", str(REPO_ROOT / "private" / "test" / "reference.jsonl")))

COND1_CSV = REPO_ROOT / "results" / "step3_test_cond1.csv"
COND2_CSV = REPO_ROOT / "results" / "step3_test_cond2.csv"

BUCKETS = ("exact_pass", "format_only_fail", "content_fail", "both_fail")
STYLE_LABELS = {"A": "Original table (A)", "E": "Transposed table (E)", "F": "Written log (F)"}


def load_cond0() -> dict[str, dict]:
    pair_map = {r["id"]: r for r in (json.loads(l) for l in TEST_PAIRING.open("r", encoding="utf-8"))}
    ref_map = {r["id"]: r["expected"] for r in (json.loads(l) for l in TEST_REFERENCE.open("r", encoding="utf-8"))}
    sc0_map = {r["id"]: r for r in (json.loads(l) for l in COND0_SCORES.open("r", encoding="utf-8"))}
    resp_map = {r["id"]: r for r in (json.loads(l) for l in COND0_RESPONSES.open("r", encoding="utf-8"))}

    out = {}
    for pid, meta in pair_map.items():
        s0 = sc0_map[pid]
        r0 = resp_map[pid]
        raw_text = r0.get("answer", r0.get("text", ""))
        stop = r0.get("finish", "completed")
        sc = score_reply(raw_text, stop, meta["task"], ref_map[pid])
        # Verify exact match agrees 100% with frozen Condition 0 official scores.jsonl
        assert bool(sc["exact"]) == bool(s0["exact"]), f"Cond0 mismatch on {pid}: {sc['exact']} vs {s0['exact']}"
        out[pid] = {
            "id": pid,
            "family": meta["family"],
            "style": meta["style"],
            "task": meta["task"],
            "control": meta["control"] or "main",
            "exact": bool(s0["exact"]),
            "structure": bool(s0["valid"]),
            "bucket": sc["bucket"],
        }
    assert sum(v["exact"] for v in out.values()) == 32
    return out


def load_csv_cond(path: Path) -> dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {
                "id": r["id"],
                "family": r["family"],
                "style": r["style"],
                "task": r["task"],
                "control": r["control"],
                "exact": r["exact"] == "True",
                "structure": r["structure"] == "True",
                "bucket": r["bucket"],
            }
    assert len(out) == 740
    return out


def bucket_summary(records: list[dict]) -> dict:
    n = len(records)
    c = collections.Counter(r["bucket"] for r in records)
    k = c["exact_pass"]
    return {
        "n": n,
        "exact_pass": k,
        "exact_pct": round(100.0 * k / n, 2) if n else 0.0,
        "format_only_fail": c["format_only_fail"],
        "content_fail": c["content_fail"],
        "both_fail": c["both_fail"],
    }


def paired_comparison(
    cond_a: dict[str, dict],
    cond_b: dict[str, dict],
    ids: list[str],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict:
    """Compare B minus A on paired binary exact-pass outcomes."""
    a_arr = np.array([int(cond_a[i]["exact"]) for i in ids], dtype=np.int64)
    b_arr = np.array([int(cond_b[i]["exact"]) for i in ids], dtype=np.int64)
    # Discordant pairs: b = (B=1, A=0), c = (B=0, A=1)
    b_cnt = int(np.sum((b_arr == 1) & (a_arr == 0)))
    c_cnt = int(np.sum((b_arr == 0) & (a_arr == 1)))
    if b_cnt + c_cnt == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b_cnt, c_cnt), b_cnt + c_cnt, 0.5, alternative="two-sided").pvalue)

    delta_pp = 100.0 * float(np.mean(b_arr - a_arr))

    # Cluster bootstrap by office family
    fam_to_idx: dict[str, list[int]] = collections.defaultdict(list)
    for pos, pid in enumerate(ids):
        fam_to_idx[cond_a[pid]["family"]].append(pos)
    fams = sorted(fam_to_idx.keys())
    fam_diff = np.array([np.sum(b_arr[fam_to_idx[f]] - a_arr[fam_to_idx[f]]) for f in fams], dtype=np.float64)
    fam_size = np.array([len(fam_to_idx[f]) for f in fams], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fams), size=(n_boot, len(fams)))
    boot_deltas = 100.0 * (fam_diff[idx].sum(axis=1) / fam_size[idx].sum(axis=1))
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])

    return {
        "n": len(ids),
        "n_clusters": len(fams),
        "a_exact": int(a_arr.sum()),
        "b_exact": int(b_arr.sum()),
        "delta_pp": round(delta_pp, 2),
        "ci_95_low_pp": round(float(ci_low), 2),
        "ci_95_high_pp": round(float(ci_high), 2),
        "mcnemar_b_gain": b_cnt,
        "mcnemar_c_loss": c_cnt,
        "mcnemar_p": p_val,
    }


def make_chart(stats: dict, out_png: Path) -> None:
    categories = [
        ("Overall\n(N=740)", stats["overall"]),
        ("Navigation\n(N=120)", stats["by_task"]["navigation"]),
        ("Direct\n(N=240)", stats["by_task"]["direct"]),
        ("Reverse\n(N=200)", stats["by_task"]["reverse"]),
        ("Evidence\n(N=180)", stats["by_task"]["evidence"]),
    ]
    labels = [c[0] for c in categories]
    c0_vals = [c[1]["cond0"]["exact_pct"] for c in categories]
    c1_vals = [c[1]["cond1"]["exact_pct"] for c in categories]
    c2_vals = [c[1]["cond2"]["exact_pct"] for c in categories]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    b0 = ax.bar(x - width, c0_vals, width, label="Cond 0: Untuned + Original Prompt", color="#94a3b8")
    b1 = ax.bar(x, c1_vals, width, label="Cond 1: Untuned + Blank Template", color="#3b82f6")
    b2 = ax.bar(x + width, c2_vals, width, label="Cond 2: QLoRA SFT (Epoch 2) + Blank Template", color="#10b981")

    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylabel("Exact Match Pass Rate (%)", fontsize=11)
    ax.set_title("Qwen2.5-3B-Instruct Frozen Independent Test Set (N = 740, 40 Office Families)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, max(100, max(c0_vals + c1_vals + c2_vals) + 12))
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    c0 = load_cond0()
    c1 = load_csv_cond(COND1_CSV)
    c2 = load_csv_cond(COND2_CSV)
    ids = sorted(c0.keys())
    assert set(ids) == set(c1.keys()) == set(c2.keys())

    def summarize_group(group_ids: list[str]) -> dict:
        return {
            "cond0": bucket_summary([c0[i] for i in group_ids]),
            "cond1": bucket_summary([c1[i] for i in group_ids]),
            "cond2": bucket_summary([c2[i] for i in group_ids]),
            "cond1_vs_0": paired_comparison(c0, c1, group_ids),
            "cond2_vs_1": paired_comparison(c1, c2, group_ids),
            "cond2_vs_0": paired_comparison(c0, c2, group_ids),
        }

    tasks = ["navigation", "direct", "reverse", "evidence"]
    styles = ["A", "E", "F"]
    controls = ["main", "absent", "ambiguous", "relocate", "switch", "position", "substitute", "desk_substitution"]

    stats = {
        "overall": summarize_group(ids),
        "by_task": {t: summarize_group([i for i in ids if c0[i]["task"] == t]) for t in tasks},
        "by_style": {s: summarize_group([i for i in ids if c0[i]["style"] == s]) for s in styles},
        "by_control": {k: summarize_group([i for i in ids if c0[i]["control"] == k]) for k in controls},
    }

    stats_path = REPO_ROOT / "results" / "final_test_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    # Flat CSV summary
    csv_rows = []
    for scope, group_dict in [
        ("overall", {"all": stats["overall"]}),
        ("task", stats["by_task"]),
        ("layout", stats["by_style"]),
        ("control", stats["by_control"]),
    ]:
        for name, entry in group_dict.items():
            for cname in ("cond0", "cond1", "cond2"):
                b = entry[cname]
                csv_rows.append(
                    {
                        "scope": scope,
                        "group": name,
                        "condition": cname,
                        "n": b["n"],
                        "exact_pass": b["exact_pass"],
                        "exact_pct": b["exact_pct"],
                        "format_only_fail": b["format_only_fail"],
                        "content_fail": b["content_fail"],
                        "both_fail": b["both_fail"],
                    }
                )
    csv_path = REPO_ROOT / "results" / "final_test_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    chart_path = REPO_ROOT / "docs" / "results_comparison.png"
    make_chart(stats, chart_path)

    # Print clean summary
    ov = stats["overall"]
    print("=== FINAL FROZEN TEST RESULTS (N = 740) ===")
    for cname, label in [
        ("cond0", "Cond 0 (Untuned + Original)"),
        ("cond1", "Cond 1 (Untuned + Blank Template)"),
        ("cond2", "Cond 2 (QLoRA SFT Epoch 2 + Blank Template)"),
    ]:
        b = ov[cname]
        print(
            f"{label:44s}: {b['exact_pass']:3d}/{b['n']} ({b['exact_pct']:5.1f}%) | "
            f"fmt_only={b['format_only_fail']} content={b['content_fail']} both={b['both_fail']}"
        )
    print("\n=== PAIRWISE COMPARISONS (Overall, 10,000 cluster bootstrap by family) ===")
    for comp in ("cond1_vs_0", "cond2_vs_1", "cond2_vs_0"):
        p = ov[comp]
        print(
            f"{comp:10s}: delta={p['delta_pp']:+6.2f} pp, 95% CI [{p['ci_95_low_pp']:+6.2f}, {p['ci_95_high_pp']:+6.2f}], "
            f"McNemar b={p['mcnemar_b_gain']} c={p['mcnemar_c_loss']} p={p['mcnemar_p']:.3e}"
        )


if __name__ == "__main__":
    main()
