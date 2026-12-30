"""Direct per-sample end-to-end latency measurement across the full audit pipeline.

Measures wall-clock latency for each individual sample through:
  1. Model inference (PyTorch forward + softmax + argmax)
  2. Gradient SHAP (original + noisy perturbation for stability)
  3. LIME (continuous-space local surrogate)
  4. ETI computation (fidelity + stability + consistency + routing)
  5. Canonical JSON serialization & SHA-256 hashing (decision + explanation)
  6. Local off-chain storage write (temporary isolated directory)
  7. Blockchain transaction submission & confirmation (local Hardhat node)

Explicitly distinguishes DIRECTLY MEASURED end-to-end per-sample wall-clock latency
from the SUM OF COMPONENT AVERAGES, and reports unmeasured Python/orchestration overhead.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blockchain.blockchain_logger import BlockchainAuditLogger, DEFAULT_RPC_URL
from blockchain.storage import LocalOffChainStorage, compute_json_sha256
from xai_eti import CLASS_NAMES, compute_overlap_topk, load_data_and_model, predict_proba_fn

OUTPUT_DIR = REPO_ROOT / "results" / "blockchain"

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


def _stats(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def run_e2e_measurement(
    num_samples: int = 10,
    num_background: int = 250,
    top_k: int = 15,
    eti_threshold: float = 0.75,
    seed: int = 42,
    rpc_url: str = DEFAULT_RPC_URL,
) -> Dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Load model & data (one-time startup; NOT counted inside per-sample runtime latency)
    ckpt_rel = "saved_models/mlp/global_model_round_15.pt"
    model, device, X_train, X_test, y_test, feature_cols = load_data_and_model(ckpt_rel)
    proba_fn = predict_proba_fn(model, device)
    model_sha256 = hashlib.sha256((REPO_ROOT / ckpt_rel).read_bytes()).hexdigest()

    bg_indices = rng.choice(len(X_train), size=num_background, replace=False)
    bg_tensor = torch.tensor(X_train[bg_indices], dtype=torch.float32, device=device)
    explainer_shap = shap.GradientExplainer(model, bg_tensor)
    explainer_lime = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_cols,
        class_names=CLASS_NAMES,
        mode="classification",
        discretize_continuous=False,
        random_state=seed,
    )

    # Pick stratified subset matching existing 50-sample seed ordering where available
    existing_jsonl = REPO_ROOT / "results" / "xai_per_sample_records.jsonl"
    if existing_jsonl.is_file():
        existing_recs = [json.loads(ln) for ln in existing_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_cls: Dict[str, List[int]] = {}
        for r in existing_recs:
            by_cls.setdefault(r["predicted_class"], []).append(int(r["sample_id"]))
        chosen: List[int] = []
        while len(chosen) < num_samples:
            added = False
            for cls in CLASS_NAMES:
                if by_cls.get(cls) and len(chosen) < num_samples:
                    chosen.append(by_cls[cls].pop(0))
                    added = True
            if not added:
                break
        sample_indices = chosen[:num_samples]
    else:
        sample_indices = rng.choice(len(X_test), size=num_samples, replace=False).tolist()

    bc_logger = BlockchainAuditLogger(rpc_url=rpc_url)
    run_tag = uuid.uuid4().hex[:8]
    rows: List[Dict[str, Any]] = []

    print(f"\n=== Direct End-to-End Per-Sample Latency Measurement (n={len(sample_indices)}, run_tag={run_tag}) ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_storage = LocalOffChainStorage(base_dir=Path(tmpdir) / "offchain", repo_root=Path(tmpdir))

        # Warm-up inference (untimed) so one-time PyTorch/CPU lazy init does not skew sample 1
        _ = proba_fn(X_test[sample_indices[:1]])

        for i, sample_idx in enumerate(sample_indices, start=1):
            x_row = X_test[sample_idx]
            x_batch = x_row.reshape(1, -1)
            actual_cls = CLASS_NAMES[int(y_test[sample_idx])]

            # Start direct wall-clock end-to-end timer
            t_e2e_start = time.perf_counter()

            # 1. Model inference
            t0 = time.perf_counter()
            probs = proba_fn(x_batch)[0]
            pred_cls_idx = int(np.argmax(probs))
            pred_cls = CLASS_NAMES[pred_cls_idx]
            pred_conf = float(probs[pred_cls_idx])
            inf_ms = (time.perf_counter() - t0) * 1000.0

            # 2. Gradient SHAP (original + noisy perturbation)
            t0 = time.perf_counter()
            sample_t = torch.tensor(x_batch, dtype=torch.float32, device=device)
            sv_raw = explainer_shap.shap_values(sample_t, nsamples=200)
            sv_arr = np.stack(sv_raw, axis=-1) if isinstance(sv_raw, list) else np.array(sv_raw)
            shap_attr = sv_arr[0, :, pred_cls_idx]

            noise = rng.normal(0, 0.01, size=x_batch.shape).astype(np.float32)
            noisy_t = torch.tensor(x_batch + noise, dtype=torch.float32, device=device)
            svn_raw = explainer_shap.shap_values(noisy_t, nsamples=200)
            svn_arr = np.stack(svn_raw, axis=-1) if isinstance(svn_raw, list) else np.array(svn_raw)
            shap_noisy_attr = svn_arr[0, :, pred_cls_idx]
            shap_ms = (time.perf_counter() - t0) * 1000.0

            # 3. LIME
            t0 = time.perf_counter()
            exp = explainer_lime.explain_instance(
                data_row=x_row,
                predict_fn=proba_fn,
                labels=(pred_cls_idx,),
                num_features=len(feature_cols),
                num_samples=2000,
            )
            lime_attr = np.zeros_like(shap_attr)
            for feat_idx, weight in exp.as_map()[pred_cls_idx]:
                lime_attr[feat_idx] = weight
            lime_top_dict = {lbl: round(float(w), 6) for lbl, w in exp.as_list(label=pred_cls_idx)[:top_k]}
            lime_ms = (time.perf_counter() - t0) * 1000.0

            # 4. ETI computation
            t0 = time.perf_counter()
            local_p = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else pred_conf
            point_fid = float(np.clip(1.0 - abs(pred_conf - local_p), 0.0, 1.0))
            r2_fid = float(np.clip(exp.score, 0.0, 1.0))
            fid_i = 0.5 * (point_fid + r2_fid)
            stab_i = compute_overlap_topk(shap_attr, shap_noisy_attr, k=top_k)
            ov_i = compute_overlap_topk(shap_attr, lime_attr, k=top_k)
            active_union = list(
                set(np.argsort(np.abs(shap_attr))[-top_k:])
                | set(np.argsort(np.abs(lime_attr))[-top_k:])
            )
            rho, _ = spearmanr(np.abs(shap_attr[active_union]), np.abs(lime_attr[active_union]))
            sp_i = float(np.clip((rho + 1.0) / 2.0 if not np.isnan(rho) else 0.5, 0.0, 1.0))
            cons_i = 0.5 * (ov_i + sp_i)
            eti_i = float((fid_i + stab_i + cons_i) / 3.0)
            decision_status = "auto_processed" if eti_i >= eti_threshold else "human_review_required"
            eti_ms = (time.perf_counter() - t0) * 1000.0

            # Build payloads
            top_shap_idx = np.argsort(np.abs(shap_attr))[-top_k:][::-1]
            shap_top_dict = {feature_cols[j]: round(float(shap_attr[j]), 6) for j in top_shap_idx}
            decision_id_label = f"e2e_probe_{run_tag}_mlp_r15_s{sample_idx}"
            decision_payload = {
                "data_source": "actual_e2e_latency_probe",
                "sample_id": sample_idx,
                "model_architecture": "mlp",
                "model_round": 15,
                "model_checkpoint_hash": model_sha256,
                "predicted_class": pred_cls,
                "prediction_confidence": round(pred_conf, 6),
                "actual_class": actual_cls,
                "eti_score": round(eti_i, 6),
                "decision_status": decision_status,
            }
            explanation_payload = {
                "data_source": "actual_e2e_latency_probe",
                "sample_id": sample_idx,
                "model_checkpoint_hash": model_sha256,
                "eti_components": {
                    "fidelity": round(fid_i, 6),
                    "stability": round(stab_i, 6),
                    "consistency": round(cons_i, 6),
                },
                "eti_score": round(eti_i, 6),
                "shap_explanation": shap_top_dict,
                "lime_explanation": lime_top_dict,
            }

            # 5. Deterministic canonical JSON hashing
            t0 = time.perf_counter()
            _, _ = compute_json_sha256(decision_payload)
            _, _ = compute_json_sha256(explanation_payload)
            hash_ms = (time.perf_counter() - t0) * 1000.0

            # 6. Local off-chain storage write
            t0 = time.perf_counter()
            dec_uri, _ = tmp_storage.store_json_artifact("decisions", decision_id_label, decision_payload)
            _, _ = tmp_storage.store_json_artifact("explanations", decision_id_label, explanation_payload)
            storage_ms = (time.perf_counter() - t0) * 1000.0

            # 7. Blockchain confirmation (tx submission -> receipt)
            t0 = time.perf_counter()
            tx_res = bc_logger.log_decision(
                decision_id_str=decision_id_label,
                decision_payload=decision_payload,
                explanation_payload=explanation_payload,
                model_hash_hex=model_sha256,
                eti_score=eti_i,
                anomaly_type=pred_cls,
                confidence=pred_conf,
                offchain_uri=dec_uri,
                skip_if_exists=False,
            )
            bc_ms = (time.perf_counter() - t0) * 1000.0

            measured_e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
            sum_components_ms = inf_ms + shap_ms + lime_ms + eti_ms + hash_ms + storage_ms + bc_ms
            overhead_ms = measured_e2e_ms - sum_components_ms

            row = {
                "sample_id": sample_idx,
                "actual_class": actual_cls,
                "predicted_class": pred_cls,
                "confidence": round(pred_conf, 4),
                "eti_score": round(eti_i, 4),
                "model_inference_ms": round(inf_ms, 3),
                "shap_ms": round(shap_ms, 3),
                "lime_ms": round(lime_ms, 3),
                "eti_ms": round(eti_ms, 3),
                "hashing_ms": round(hash_ms, 3),
                "offchain_storage_ms": round(storage_ms, 3),
                "blockchain_confirm_ms": round(bc_ms, 3),
                "sum_of_components_ms": round(sum_components_ms, 3),
                "measured_e2e_total_ms": round(measured_e2e_ms, 3),
                "unmeasured_overhead_ms": round(overhead_ms, 3),
                "tx_hash": tx_res["tx_hash"],
                "gas_used": tx_res["gas_used"],
            }
            rows.append(row)
            print(
                f"  [{i:2d}/{len(sample_indices)}] sample={sample_idx:5d} ({pred_cls:6s}, ETI={eti_i:.3f}) | "
                f"e2e={measured_e2e_ms:7.1f} ms | shap={shap_ms:6.1f} | lime={lime_ms:5.1f} | bc={bc_ms:5.1f}"
            )

    # Save per-sample CSV
    csv_path = OUTPUT_DIR / "e2e_latency_samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    component_keys = [
        "model_inference_ms", "shap_ms", "lime_ms", "eti_ms",
        "hashing_ms", "offchain_storage_ms", "blockchain_confirm_ms",
    ]
    comp_stats = {k: _stats([r[k] for r in rows]) for k in component_keys}
    sum_of_component_means_ms = round(sum(comp_stats[k]["mean_ms"] for k in component_keys), 3)
    direct_e2e_stats = _stats([r["measured_e2e_total_ms"] for r in rows])
    overhead_stats = _stats([r["unmeasured_overhead_ms"] for r in rows])

    summary = {
        "data_source": "actual_e2e_latency_probe_on_real_mlp_r15_and_local_hardhat",
        "num_samples_measured": len(rows),
        "model_checkpoint": ckpt_rel,
        "notes": [
            "Model, dataset, and explainer initialization (one-time startup) are excluded from per-sample latency.",
            "Off-chain storage writes used an isolated temporary directory to avoid altering existing saved artifacts.",
            "Blockchain confirmation reflects local Hardhat instant-mining, NOT multi-node PoA/WAN consensus latency.",
            "Each sample was processed individually (batch size 1), unlike batched SHAP in xai_timing_breakdown.json.",
        ],
        "components_ms": comp_stats,
        "sum_of_component_means_ms": sum_of_component_means_ms,
        "directly_measured_e2e_ms": direct_e2e_stats,
        "unmeasured_overhead_ms": overhead_stats,
        "difference_direct_mean_minus_sum_of_means_ms": round(direct_e2e_stats["mean_ms"] - sum_of_component_means_ms, 3),
    }

    summary_path = OUTPUT_DIR / "e2e_latency_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot publication-quality horizontal breakdown chart
    labels = [
        "Model Inference",
        "SHAP (Orig + Noisy)",
        "LIME Surrogate",
        "ETI Calculation",
        "SHA-256 Hashing",
        "Local Storage Write",
        "Blockchain Confirm*",
        "Sum of Comp. Means",
        "Direct Measured E2E",
    ]
    means = [comp_stats[k]["mean_ms"] for k in component_keys] + [
        sum_of_component_means_ms,
        direct_e2e_stats["mean_ms"],
    ]
    colors = ["#2e86c1", "#8e44ad", "#17a589", "#f39c12", "#7f8c8d", "#34495e", "#c0392b", "#1b4f72", "#117864"]

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=300)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, means, color=colors, edgecolor="#1c2833", height=0.64)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    max_x = max(means) if means else 1.0
    ax.set_xlim(0, max_x * 1.24)

    for bar, val in zip(bars, means):
        pct = (val / direct_e2e_stats["mean_ms"] * 100.0) if direct_e2e_stats["mean_ms"] > 0 else 0.0
        ax.text(val + max_x * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f} ms ({pct:.1f}%)", va="center", ha="left", fontsize=8.8, fontweight="bold")

    ax.axhline(6.5, color="#555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Mean Per-Sample Latency (ms)")
    ax.set_title(f"Directly Measured End-to-End Pipeline Latency (n = {len(rows)}, Single-Sample Mode)", pad=12)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(0.01, -0.02, "*Local Hardhat instant-mining development chain (not multi-node PoA/WAN latency).", fontsize=8.2, color="#555")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "e2e_latency_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[OK] Sum of component means : {sum_of_component_means_ms:.3f} ms")
    print(f"[OK] Direct measured E2E    : mean={direct_e2e_stats['mean_ms']:.3f} ms | med={direct_e2e_stats['median_ms']:.3f} ms | p95={direct_e2e_stats['p95_ms']:.3f} ms")
    print(f"[OK] Overhead difference    : {summary['difference_direct_mean_minus_sum_of_means_ms']:.3f} ms")
    print(f"[OK] Saved outputs to {OUTPUT_DIR}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure direct per-sample end-to-end NIDS audit latency")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL)
    args = parser.parse_args()
    run_e2e_measurement(num_samples=args.num_samples, rpc_url=args.rpc_url)
