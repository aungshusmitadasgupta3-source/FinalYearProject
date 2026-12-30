"""ETI threshold sensitivity analysis and effectiveness evaluation.

Uses the 50 actual per-sample inference records exported by xai_eti.py
(results/xai_per_sample_records.jsonl) without modifying the ETI formula,
retraining models, or altering existing experimental results.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, pointbiserialr

REPO_ROOT = Path(__file__).resolve().parent.parent
RECORDS_PATH = REPO_ROOT / "results" / "xai_per_sample_records.jsonl"
OUTPUT_DIR = REPO_ROOT / "results" / "blockchain"

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def load_records(path: Path = RECORDS_PATH) -> List[Dict[str, Any]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def summarize_group(label: str, values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "group": label,
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "q25": None,
            "q75": None,
        }
    arr = np.array(values, dtype=np.float64)
    return {
        "group": label,
        "count": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "q25": round(float(np.percentile(arr, 25)), 4),
        "q75": round(float(np.percentile(arr, 75)), 4),
    }


def run_threshold_sensitivity(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    n_total = len(records)
    total_correct = sum(1 for r in records if r["predicted_class"] == r["actual_class"])
    total_incorrect = n_total - total_correct

    rows: List[Dict[str, Any]] = []
    for thr in THRESHOLDS:
        auto = [r for r in records if float(r["eti_score"]) >= thr]
        review = [r for r in records if float(r["eti_score"]) < thr]

        auto_correct = sum(1 for r in auto if r["predicted_class"] == r["actual_class"])
        auto_incorrect = len(auto) - auto_correct
        review_incorrect = sum(1 for r in review if r["predicted_class"] != r["actual_class"])
        review_correct = len(review) - review_incorrect

        auto_acc_pct = round((auto_correct / len(auto)) * 100.0, 2) if auto else None
        review_capture_pct = round((review_incorrect / total_incorrect) * 100.0, 2) if total_incorrect else None
        unnecessary_review_pct = round((review_correct / total_correct) * 100.0, 2) if total_correct else None

        rows.append({
            "threshold": round(thr, 2),
            "total_samples": n_total,
            "auto_accepted": len(auto),
            "human_review_required": len(review),
            "auto_acceptance_pct": round((len(auto) / n_total) * 100.0, 2),
            "auto_accepted_correct": auto_correct,
            "auto_accepted_incorrect": auto_incorrect,
            "auto_accepted_accuracy_pct": auto_acc_pct,
            "incorrect_routed_to_review": review_incorrect,
            "correct_routed_to_review": review_correct,
            "incorrect_capture_rate_pct": review_capture_pct,
            "correct_over_routed_pct": unnecessary_review_pct,
            "baseline_overall_accuracy_pct": round((total_correct / n_total) * 100.0, 2),
        })
    return rows


def run_effectiveness_analysis(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    correct_eti = [float(r["eti_score"]) for r in records if r["predicted_class"] == r["actual_class"]]
    incorrect_eti = [float(r["eti_score"]) for r in records if r["predicted_class"] != r["actual_class"]]

    # Binary attack-vs-normal outcomes
    tp_binary = [float(r["eti_score"]) for r in records if r["actual_class"] != "Normal" and r["predicted_class"] != "Normal"]
    fp_binary = [float(r["eti_score"]) for r in records if r["actual_class"] == "Normal" and r["predicted_class"] != "Normal"]
    tn_binary = [float(r["eti_score"]) for r in records if r["actual_class"] == "Normal" and r["predicted_class"] == "Normal"]
    fn_binary = [float(r["eti_score"]) for r in records if r["actual_class"] != "Normal" and r["predicted_class"] == "Normal"]

    # Exact multi-class attack outcomes
    tp_exact_attack = [
        float(r["eti_score"]) for r in records
        if r["actual_class"] != "Normal" and r["predicted_class"] == r["actual_class"]
    ]
    misclassified_attack = [
        float(r["eti_score"]) for r in records
        if r["actual_class"] != "Normal" and r["predicted_class"] != "Normal" and r["predicted_class"] != r["actual_class"]
    ]

    # Exact multi-class confusion summary by ETI
    group_rows = [
        summarize_group("All Evaluated Samples", [float(r["eti_score"]) for r in records]),
        summarize_group("Correct (Exact Multi-Class)", correct_eti),
        summarize_group("Incorrect (Exact Multi-Class)", incorrect_eti),
        summarize_group("Attack TP (Binary: Attack->Attack)", tp_binary),
        summarize_group("Attack TP (Exact: Attack->Same Attack)", tp_exact_attack),
        summarize_group("Attack Misclassified (Attack A->Attack B)", misclassified_attack),
        summarize_group("False Positive (Normal->Attack)", fp_binary),
        summarize_group("True Negative (Normal->Normal)", tn_binary),
        summarize_group("False Negative (Attack->Normal)", fn_binary),
    ]

    for cls in ("Normal", "DoS", "Probe", "R2L", "U2R"):
        vals = [float(r["eti_score"]) for r in records if r["predicted_class"] == cls]
        group_rows.append(summarize_group(f"Predicted Class: {cls}", vals))

    # Component-level comparison (Correct vs Incorrect)
    comp_stats = {}
    for comp in ("fidelity", "stability", "consistency", "shap_lime_topk_overlap", "shap_lime_rank_alignment"):
        c_vals = [float(r["eti_components"][comp]) for r in records if r["predicted_class"] == r["actual_class"]]
        i_vals = [float(r["eti_components"][comp]) for r in records if r["predicted_class"] != r["actual_class"]]
        comp_stats[comp] = {
            "correct_mean": round(float(np.mean(c_vals)), 4) if c_vals else None,
            "incorrect_mean": round(float(np.mean(i_vals)), 4) if i_vals else None,
        }

    # Statistical tests (non-parametric Mann-Whitney U + point-biserial correlation)
    u_stat, u_p = mannwhitneyu(correct_eti, incorrect_eti, alternative="two-sided") if (correct_eti and incorrect_eti) else (None, None)
    y_corr = np.array([1 if r["predicted_class"] == r["actual_class"] else 0 for r in records], dtype=np.float64)
    eti_arr = np.array([float(r["eti_score"]) for r in records], dtype=np.float64)
    pb_r, pb_p = pointbiserialr(y_corr, eti_arr) if np.std(y_corr) > 0 and np.std(eti_arr) > 0 else (None, None)

    tp_fp_test = None
    if tp_binary and fp_binary:
        tu, tp_val = mannwhitneyu(tp_binary, fp_binary, alternative="two-sided")
        tp_fp_test = {"mann_whitney_u": round(float(tu), 4), "p_value": round(float(tp_val), 4)}

    return {
        "group_rows": group_rows,
        "component_correct_vs_incorrect": comp_stats,
        "statistical_tests": {
            "correct_vs_incorrect_mann_whitney": {
                "u_statistic": round(float(u_stat), 4) if u_stat is not None else None,
                "p_value": round(float(u_p), 4) if u_p is not None else None,
            },
            "correct_vs_incorrect_point_biserial": {
                "r": round(float(pb_r), 4) if pb_r is not None else None,
                "p_value": round(float(pb_p), 4) if pb_p is not None else None,
            },
            "binary_attack_tp_vs_fp_mann_whitney": tp_fp_test,
        },
        "raw_groups": {
            "correct_eti": correct_eti,
            "incorrect_eti": incorrect_eti,
            "tp_exact_attack": tp_exact_attack,
            "misclassified_attack": misclassified_attack,
            "fp_binary": fp_binary,
            "tn_binary": tn_binary,
            "fn_binary": fn_binary,
        },
    }


def generate_plots(
    sens_rows: List[Dict[str, Any]],
    eff: Dict[str, Any],
    output_dir: Path,
) -> None:
    thresholds = [r["threshold"] for r in sens_rows]
    auto_pct = [r["auto_acceptance_pct"] for r in sens_rows]
    auto_acc = [r["auto_accepted_accuracy_pct"] for r in sens_rows]
    baseline_acc = sens_rows[0]["baseline_overall_accuracy_pct"]

    # Plot 1: Threshold sensitivity (dual panel)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    ax1.plot(thresholds, auto_pct, marker="o", linewidth=2.2, color="#2e86c1", label="Auto-Acceptance Rate (%)")
    acc_x = [t for t, a in zip(thresholds, auto_acc) if a is not None]
    acc_y = [a for a in auto_acc if a is not None]
    ax1.plot(acc_x, acc_y, marker="s", linewidth=2.2, color="#17a589", label="Auto-Accepted Accuracy (%)")
    ax1.axhline(baseline_acc, color="#7f8c8d", linestyle="--", linewidth=1.2, label=f"Baseline Accuracy ({baseline_acc:.1f}%)")
    ax1.axvline(0.75, color="#c0392b", linestyle=":", linewidth=1.5, label="Current Threshold (0.75)")

    for x, y in zip(thresholds, auto_pct):
        ax1.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#1b4f72")
    ax1.set_title("Automation Rate vs. Auto-Accepted Accuracy", pad=12)
    ax1.set_xlabel("ETI Threshold")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_xticks(thresholds)
    ax1.set_ylim(-4, 112)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.1, loc="upper right")

    auto_ok = np.array([r["auto_accepted_correct"] for r in sens_rows])
    auto_bad = np.array([r["auto_accepted_incorrect"] for r in sens_rows])
    rev_bad = np.array([r["incorrect_routed_to_review"] for r in sens_rows])
    rev_ok = np.array([r["correct_routed_to_review"] for r in sens_rows])

    x_pos = np.arange(len(thresholds))
    w = 0.62
    ax2.bar(x_pos, auto_ok, w, label="Auto-Accepted (Correct)", color="#17a589", edgecolor="#222")
    ax2.bar(x_pos, auto_bad, w, bottom=auto_ok, label="Auto-Accepted (Incorrect)", color="#e74c3c", edgecolor="#222")
    ax2.bar(x_pos, rev_bad, w, bottom=auto_ok + auto_bad, label="Human Review (Incorrect Caught)", color="#f39c12", edgecolor="#222")
    ax2.bar(x_pos, rev_ok, w, bottom=auto_ok + auto_bad + rev_bad, label="Human Review (Correct Over-Routed)", color="#5dade2", edgecolor="#222")

    ax2.set_title("Decision Routing Outcomes by Threshold (n = 50)", pad=12)
    ax2.set_xlabel("ETI Threshold")
    ax2.set_ylabel("Number of Predictions")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{t:.2f}" for t in thresholds])
    ax2.set_ylim(0, 56)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2)

    plt.suptitle("ETI Threshold Sensitivity Analysis — Federated MLP (Round 15, Actual Samples)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "eti_threshold_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: ETI distributions (Correct vs Incorrect & Attack/Normal outcomes)
    raw = eff["raw_groups"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    c_vals, i_vals = raw["correct_eti"], raw["incorrect_eti"]
    bp1 = ax1.boxplot(
        [c_vals, i_vals],
        tick_labels=[f"Correct\n(n={len(c_vals)})", f"Incorrect\n(n={len(i_vals)})"],
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#c0392b", "markeredgecolor": "#111"},
    )
    for patch, color in zip(bp1["boxes"], ["#17a589", "#e74c3c"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    # Overlay jittered points for transparency at n=50
    rng = np.random.default_rng(42)
    for idx, vals in enumerate([c_vals, i_vals], start=1):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax1.scatter(np.full(len(vals), idx) + jitter, vals, color="#1c2833", alpha=0.55, s=22, zorder=4)
        ax1.text(idx, max(vals) + 0.025, f"mean={np.mean(vals):.3f}\nmed={np.median(vals):.3f}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.axhline(0.75, color="#c0392b", linestyle=":", linewidth=1.4, label="Threshold = 0.75")
    ax1.set_title("ETI: Correct vs. Incorrect Predictions", pad=14)
    ax1.set_ylabel("Per-Sample ETI Score")
    ax1.set_ylim(0.38, 1.00)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5)

    # Panel 2: Attack / Normal outcome groups (only non-empty groups)
    candidate_groups = [
        ("Attack TP\n(Exact)", raw["tp_exact_attack"], "#17a589"),
        ("Attack\n(Misclass.)", raw["misclassified_attack"], "#f39c12"),
        ("False Pos.\n(Norm→Atk)", raw["fp_binary"], "#e74c3c"),
        ("True Neg.\n(Norm→Norm)", raw["tn_binary"], "#2e86c1"),
        ("False Neg.\n(Atk→Norm)", raw["fn_binary"], "#8e44ad"),
    ]
    active = [(lbl, vals, col) for lbl, vals, col in candidate_groups if len(vals) > 0]
    bp2 = ax2.boxplot(
        [vals for _, vals, _ in active],
        tick_labels=[f"{lbl}\n(n={len(vals)})" for lbl, vals, _ in active],
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#c0392b", "markeredgecolor": "#111"},
    )
    for patch, (_, _, col) in zip(bp2["boxes"], active):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    for idx, (_, vals, _) in enumerate(active, start=1):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax2.scatter(np.full(len(vals), idx) + jitter, vals, color="#1c2833", alpha=0.55, s=20, zorder=4)
        ax2.text(idx, max(vals) + 0.02, f"{np.mean(vals):.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.axhline(0.75, color="#c0392b", linestyle=":", linewidth=1.4, label="Threshold = 0.75")
    ax2.set_title("ETI by Detection Outcome (Mean Annotated)", pad=14)
    ax2.set_ylabel("Per-Sample ETI Score")
    ax2.set_ylim(0.38, 1.00)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.5)

    plt.suptitle("ETI Effectiveness Evaluation — Actual vs. Predicted Classifications (n = 50)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "eti_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_records()
    sens_rows = run_threshold_sensitivity(records)
    eff = run_effectiveness_analysis(records)

    # Write threshold sensitivity CSV
    sens_csv = OUTPUT_DIR / "eti_threshold_sensitivity.csv"
    with sens_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sens_rows)

    # Write effectiveness stats CSV
    eff_csv = OUTPUT_DIR / "eti_effectiveness_stats.csv"
    with eff_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eff["group_rows"][0].keys()))
        writer.writeheader()
        writer.writerows(eff["group_rows"])

    # Write JSON summary
    summary_json = OUTPUT_DIR / "eti_evaluation_summary.json"
    summary_json.write_text(
        json.dumps({
            "num_samples": len(records),
            "threshold_sensitivity": sens_rows,
            "effectiveness_groups": eff["group_rows"],
            "component_correct_vs_incorrect": eff["component_correct_vs_incorrect"],
            "statistical_tests": eff["statistical_tests"],
        }, indent=2),
        encoding="utf-8",
    )

    generate_plots(sens_rows, eff, OUTPUT_DIR)

    print("\n=== ETI Threshold Sensitivity (n = 50 Actual Inference Records) ===")
    for r in sens_rows:
        acc_str = f"{r['auto_accepted_accuracy_pct']:5.1f}%" if r["auto_accepted_accuracy_pct"] is not None else "  N/A "
        print(
            f"  thr={r['threshold']:.2f} | auto={r['auto_accepted']:2d} ({r['auto_acceptance_pct']:5.1f}%) | "
            f"rev={r['human_review_required']:2d} | auto_acc={acc_str} | "
            f"err_caught={r['incorrect_routed_to_review']:2d} | ok_over_routed={r['correct_routed_to_review']:2d}"
        )

    print("\n=== ETI Effectiveness Summary ===")
    for g in eff["group_rows"][:9]:
        print(f"  {g['group']:42s} | n={g['count']:2d} | mean={g['mean']} | med={g['median']} | std={g['std']}")
    print("\nStatistical tests:", json.dumps(eff["statistical_tests"], indent=2))
    print(f"\n[OK] Saved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
