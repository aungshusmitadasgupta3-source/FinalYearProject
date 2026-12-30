import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
import shap
from lime.lime_tabular import LimeTabularExplainer

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from models.mlp_model import NIDS_MLP

CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Publication-grade Matplotlib styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def load_data_and_model(checkpoint_rel_path: str = "saved_models/mlp/global_model_round_15.pt"):
    train_df = pd.read_csv(BASE_DIR / "dataset" / "processed" / "train_processed.csv")
    test_df = pd.read_csv(BASE_DIR / "dataset" / "processed" / "test_processed.csv")

    feature_cols = [c for c in train_df.columns if c not in ("target", "attack_category")]
    X_train = train_df[feature_cols].values.astype(np.float32)
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df["target"].values

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NIDS_MLP(input_dim=len(feature_cols), num_classes=len(CLASS_NAMES)).to(device)
    ckpt_path = BASE_DIR / checkpoint_rel_path
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    return model, device, X_train, X_test, y_test, feature_cols


def predict_proba_fn(model: torch.nn.Module, device: torch.device):
    def _predict(x_numpy: np.ndarray) -> np.ndarray:
        tensor_x = torch.tensor(x_numpy, dtype=torch.float32, device=device)
        with torch.no_grad():
            probs = F.softmax(model(tensor_x), dim=1).cpu().numpy()
        return probs
    return _predict


def compute_overlap_topk(vec_a: np.ndarray, vec_b: np.ndarray, k: int = 15) -> float:
    """Overlap coefficient |A ∩ B| / k for top-k attributed features."""
    top_a = set(np.argsort(np.abs(vec_a))[-k:])
    top_b = set(np.argsort(np.abs(vec_b))[-k:])
    return len(top_a & top_b) / float(k)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color="#888888")
    ax.set_axisbelow(True)


def save_shap_plot(feature_cols: list, mean_abs_shap: np.ndarray, save_path: Path, top_n: int = 15):
    top_idx = np.argsort(mean_abs_shap)[-top_n:]
    features = [feature_cols[i] for i in top_idx]
    values = mean_abs_shap[top_idx]

    cmap = plt.cm.YlGnBu(np.linspace(0.45, 0.92, top_n))

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    bars = ax.barh(features, values, color=cmap, edgecolor="#1b365d", height=0.68, linewidth=0.8)

    max_val = float(np.max(values)) if len(values) > 0 else 1.0
    ax.set_xlim(0, max_val * 1.18)

    for bar, val in zip(bars, values):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#1b365d",
        )

    ax.set_title("Global SHAP Feature Importance — Federated MLP (NSL-KDD, Round 15)", pad=14, loc="left")
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Model Output)", labelpad=8)
    style_axes(ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_lime_plot(lime_exp, pred_class_name: str, confidence: float, sample_id: int, save_path: Path, top_n: int = 12):
    exp_list = lime_exp.as_list(label=list(lime_exp.as_map().keys())[0])[:top_n]
    exp_list = list(reversed(exp_list))

    labels = [item[0] for item in exp_list]
    weights = np.array([item[1] for item in exp_list])
    colors = ["#c0392b" if w > 0 else "#1f618d" for w in weights]

    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=300)
    bars = ax.barh(labels, weights, color=colors, edgecolor="#222222", height=0.65, linewidth=0.8)
    ax.axvline(0, color="#222222", linewidth=1.1)

    max_abs = float(np.max(np.abs(weights))) if len(weights) > 0 else 0.1
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)

    use_sci = max_abs < 1e-3
    for bar, w in zip(bars, weights):
        offset = max_abs * 0.025 if w >= 0 else -max_abs * 0.025
        ha = "left" if w >= 0 else "right"
        label_str = f"{w:+.2e}" if use_sci else f"{w:+.4f}"
        ax.text(
            w + offset,
            bar.get_y() + bar.get_height() / 2,
            label_str,
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color="#222222",
        )

    ax.set_title(
        f"Local LIME Explanation — Test Sample #{sample_id} "
        f"(Predicted: {pred_class_name} | Confidence: {confidence*100:.2f}%)",
        pad=14,
        loc="left",
    )
    ax.set_xlabel("Local Continuous Surrogate Weight (Red = Supports Attack | Blue = Opposes)", labelpad=8)
    style_axes(ax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_eti_plot(eti_summary: dict, save_path: Path):
    metrics = [
        "Fidelity\n(Local Surrogate Fit)",
        "Stability\n(Perturbation Overlap)",
        "Consistency\n(SHAP-LIME Agreement)",
        "Composite ETI\n(Overall Trust Score)",
    ]
    scores = [
        eti_summary["fidelity_score"],
        eti_summary["stability_score"],
        eti_summary["cross_method_consistency"],
        eti_summary["explainability_trust_index_ETI"],
    ]
    colors = ["#2e86c1", "#17a589", "#5b2c6f", "#1b4f72"]

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=300)
    bars = ax.bar(metrics, scores, color=colors, edgecolor="#1c2833", width=0.52, linewidth=0.9)
    ax.set_ylim(0, 1.12)

    for bar, sc in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            sc + 0.025,
            f"{sc:.4f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1c2833",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#888888")
    ax.set_axisbelow(True)
    ax.set_ylabel("Normalized Score [0.0 – 1.0]", labelpad=8)
    ax.set_title("Explainability Trust Index (ETI) Breakdown — Federated MLP", pad=14, loc="left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_xai_and_eti(
    num_background: int = 250,
    num_eval_samples: int = 50,
    top_k: int = 15,
    seed: int = 42,
    eti_threshold: float = 0.75,
    export_per_sample: bool = True,
    checkpoint_rel_path: str = "saved_models/mlp/global_model_round_15.pt",
    save_plots: bool = True,
):
    rng = np.random.default_rng(seed)
    results_dir = BASE_DIR / "results"
    os.makedirs(results_dir, exist_ok=True)

    model, device, X_train, X_test, y_test, feature_cols = load_data_and_model(checkpoint_rel_path)
    proba_fn = predict_proba_fn(model, device)
    ckpt_path = BASE_DIR / checkpoint_rel_path
    model_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Stratified sample across predicted classes
    t_inf_start = time.perf_counter()
    all_preds = np.argmax(proba_fn(X_test), axis=1)
    eval_indices = []
    per_class_quota = max(1, num_eval_samples // len(CLASS_NAMES))
    for cls_idx in range(len(CLASS_NAMES)):
        cls_pool = np.where(all_preds == cls_idx)[0]
        if len(cls_pool) > 0:
            chosen = rng.choice(cls_pool, size=min(per_class_quota, len(cls_pool)), replace=False)
            eval_indices.extend(chosen.tolist())

    if len(eval_indices) < num_eval_samples:
        remaining = list(set(range(len(X_test))) - set(eval_indices))
        extra = rng.choice(remaining, size=num_eval_samples - len(eval_indices), replace=False)
        eval_indices.extend(extra.tolist())

    eval_indices = np.array(eval_indices[:num_eval_samples])
    X_eval = X_test[eval_indices]
    eval_probs = proba_fn(X_eval)
    eval_preds = np.argmax(eval_probs, axis=1)
    inference_time_ms = (time.perf_counter() - t_inf_start) * 1000.0

    # 1. Gradient SHAP Explanations
    t_shap_start = time.perf_counter()
    bg_indices = rng.choice(len(X_train), size=num_background, replace=False)
    bg_tensor = torch.tensor(X_train[bg_indices], dtype=torch.float32, device=device)
    eval_tensor = torch.tensor(X_eval, dtype=torch.float32, device=device)

    explainer_shap = shap.GradientExplainer(model, bg_tensor)
    shap_values_raw = explainer_shap.shap_values(eval_tensor, nsamples=200)
    shap_array = np.stack(shap_values_raw, axis=-1) if isinstance(shap_values_raw, list) else np.array(shap_values_raw)
    shap_pred_attr = np.array([shap_array[i, :, eval_preds[i]] for i in range(len(X_eval))])

    # Perturbed SHAP for Stability calculation
    noise = rng.normal(0, 0.01, size=X_eval.shape).astype(np.float32)
    noisy_tensor = torch.tensor(X_eval + noise, dtype=torch.float32, device=device)
    shap_noisy_raw = explainer_shap.shap_values(noisy_tensor, nsamples=200)
    shap_noisy_arr = np.stack(shap_noisy_raw, axis=-1) if isinstance(shap_noisy_raw, list) else np.array(shap_noisy_raw)
    shap_noisy_attr = np.array([shap_noisy_arr[i, :, eval_preds[i]] for i in range(len(X_eval))])
    shap_time_ms = (time.perf_counter() - t_shap_start) * 1000.0

    # 2. Continuous-Space LIME Explanations (Default dimensionality-scaled kernel_width)
    t_lime_start = time.perf_counter()
    explainer_lime = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_cols,
        class_names=CLASS_NAMES,
        mode="classification",
        discretize_continuous=False,
        random_state=seed,
    )

    lime_pred_attr = np.zeros_like(shap_pred_attr)
    lime_fidelities = []
    lime_top_dicts = []
    attack_sample_exp = None
    attack_sample_meta = None
    fallback_attack_exp = None
    fallback_attack_meta = None

    for i in range(len(X_eval)):
        pred_cls = int(eval_preds[i])
        pred_conf = float(eval_probs[i, pred_cls])

        exp = explainer_lime.explain_instance(
            data_row=X_eval[i],
            predict_fn=proba_fn,
            labels=(pred_cls,),
            num_features=len(feature_cols),
            num_samples=2000,
        )
        for feat_idx, weight in exp.as_map()[pred_cls]:
            lime_pred_attr[i, feat_idx] = weight
        lime_top_dicts.append({
            label: round(float(weight), 6)
            for label, weight in exp.as_list(label=pred_cls)[:top_k]
        })

        true_p = pred_conf
        local_p = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else true_p
        point_fidelity = float(np.clip(1.0 - abs(true_p - local_p), 0.0, 1.0))
        r2_fidelity = float(np.clip(exp.score, 0.0, 1.0))
        lime_fidelities.append(0.5 * (point_fidelity + r2_fidelity))

        # Prefer an attack sample with 70%-96% confidence so LIME weights are non-saturated
        if pred_cls != 0 and 0.70 <= pred_conf <= 0.96 and attack_sample_exp is None:
            attack_sample_exp = exp
            attack_sample_meta = (CLASS_NAMES[pred_cls], pred_conf, int(eval_indices[i]))

        if pred_cls != 0 and fallback_attack_exp is None:
            fallback_attack_exp = exp
            fallback_attack_meta = (CLASS_NAMES[pred_cls], pred_conf, int(eval_indices[i]))

    if attack_sample_exp is None:
        if fallback_attack_exp is not None:
            attack_sample_exp = fallback_attack_exp
            attack_sample_meta = fallback_attack_meta
        else:
            pred_cls = int(eval_preds[0])
            attack_sample_exp = explainer_lime.explain_instance(
                data_row=X_eval[0],
                predict_fn=proba_fn,
                labels=(pred_cls,),
                num_features=len(feature_cols),
                num_samples=2000,
            )
            attack_sample_meta = (CLASS_NAMES[pred_cls], float(eval_probs[0, pred_cls]), int(eval_indices[0]))

    lime_time_ms = (time.perf_counter() - t_lime_start) * 1000.0

    # 3. Compute Explainability Trust Index (ETI) Metrics
    t_eti_start = time.perf_counter()
    stability_scores = []
    consistency_overlap_scores = []
    consistency_spearman_scores = []
    per_sample_records = []

    for i in range(len(X_eval)):
        stab_i = compute_overlap_topk(shap_pred_attr[i], shap_noisy_attr[i], k=top_k)
        ov_i = compute_overlap_topk(shap_pred_attr[i], lime_pred_attr[i], k=top_k)
        stability_scores.append(stab_i)
        consistency_overlap_scores.append(ov_i)

        active_union = list(
            set(np.argsort(np.abs(shap_pred_attr[i]))[-top_k:])
            | set(np.argsort(np.abs(lime_pred_attr[i]))[-top_k:])
        )
        rho, _ = spearmanr(np.abs(shap_pred_attr[i, active_union]), np.abs(lime_pred_attr[i, active_union]))
        sp_i = float(np.clip((rho + 1.0) / 2.0 if not np.isnan(rho) else 0.5, 0.0, 1.0))
        consistency_spearman_scores.append(sp_i)

        fid_i = float(lime_fidelities[i])
        cons_i = float(0.5 * (ov_i + sp_i))
        eti_i = float((fid_i + stab_i + cons_i) / 3.0)
        pred_cls = int(eval_preds[i])
        actual_cls = int(y_test[eval_indices[i]])
        top_shap_idx = np.argsort(np.abs(shap_pred_attr[i]))[-top_k:][::-1]
        shap_top_dict = {
            feature_cols[j]: round(float(shap_pred_attr[i, j]), 6)
            for j in top_shap_idx
        }

        per_sample_records.append({
            "data_source": "actual_xai_inference",
            "sample_id": int(eval_indices[i]),
            "model_architecture": "mlp",
            "model_round": 15,
            "model_checkpoint_hash": model_sha256,
            "predicted_class": CLASS_NAMES[pred_cls],
            "prediction_confidence": round(float(eval_probs[i, pred_cls]), 6),
            "actual_class": CLASS_NAMES[actual_cls],
            "shap_explanation": shap_top_dict,
            "lime_explanation": lime_top_dicts[i],
            "eti_components": {
                "fidelity": round(fid_i, 6),
                "stability": round(float(stab_i), 6),
                "consistency": round(cons_i, 6),
                "shap_lime_topk_overlap": round(float(ov_i), 6),
                "shap_lime_rank_alignment": round(sp_i, 6),
            },
            "eti_score": round(eti_i, 6),
            "eti_threshold": eti_threshold,
            "decision_status": "auto_processed" if eti_i >= eti_threshold else "human_review_required",
        })

    eti_time_ms = (time.perf_counter() - t_eti_start) * 1000.0

    if export_per_sample:
        jsonl_path = results_dir / "xai_per_sample_records.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in per_sample_records:
                f.write(json.dumps(rec) + "\n")
        timing_path = results_dir / "xai_timing_breakdown.json"
        timing_info = {
            "num_evaluated_samples": int(len(X_eval)),
            "model_inference_total_ms": round(inference_time_ms, 3),
            "shap_total_ms": round(shap_time_ms, 3),
            "lime_total_ms": round(lime_time_ms, 3),
            "eti_total_ms": round(eti_time_ms, 3),
            "shap_per_sample_ms": round(shap_time_ms / max(len(X_eval), 1), 3),
            "lime_per_sample_ms": round(lime_time_ms / max(len(X_eval), 1), 3),
            "eti_per_sample_ms": round(eti_time_ms / max(len(X_eval), 1), 3),
        }
        timing_path.write_text(json.dumps(timing_info, indent=4), encoding="utf-8")

    mean_fidelity = float(np.mean(lime_fidelities))
    mean_stability = float(np.mean(stability_scores))
    mean_consistency = float(0.5 * (np.mean(consistency_overlap_scores) + np.mean(consistency_spearman_scores)))
    eti_score = float((mean_fidelity + mean_stability + mean_consistency) / 3.0)

    eti_summary = {
        "model": "MLP (Round 15, Class-Weighted)",
        "num_evaluated_samples": int(len(X_eval)),
        "top_k_features": top_k,
        "fidelity_score": round(mean_fidelity, 4),
        "stability_score": round(mean_stability, 4),
        "cross_method_consistency": round(mean_consistency, 4),
        "shap_lime_topk_overlap": round(float(np.mean(consistency_overlap_scores)), 4),
        "shap_lime_rank_alignment": round(float(np.mean(consistency_spearman_scores)), 4),
        "explainability_trust_index_ETI": round(eti_score, 4),
    }

    with open(results_dir / "eti_report.json", "w") as f:
        json.dump(eti_summary, f, indent=4)
    pd.DataFrame([eti_summary]).to_csv(results_dir / "eti_summary.csv", index=False)

    # 4. Save All 3 High-Resolution 300-DPI Publication Figures (optional to avoid overwriting existing plots)
    mean_abs_shap = np.mean(np.abs(shap_pred_attr), axis=0)
    if save_plots:
        save_shap_plot(feature_cols, mean_abs_shap, results_dir / "shap_top15_features.png", top_n=15)
        save_lime_plot(
            attack_sample_exp,
            pred_class_name=attack_sample_meta[0],
            confidence=attack_sample_meta[1],
            sample_id=attack_sample_meta[2],
            save_path=results_dir / "lime_sample_explanation.png",
            top_n=12,
        )
        save_eti_plot(eti_summary, results_dir / "eti_assessment.png")

    top_15_idx = np.argsort(mean_abs_shap)[-15:]
    top_features_df = pd.DataFrame({
        "Feature": [feature_cols[i] for i in reversed(top_15_idx)],
        "Mean_Abs_SHAP": [round(float(mean_abs_shap[i]), 6) for i in reversed(top_15_idx)],
    })
    top_features_df.to_csv(results_dir / "top_shap_features.csv", index=False)

    print("\n================ EXPLAINABLE AI & ETI SUMMARY ================")
    for k, v in eti_summary.items():
        print(f"  {k}: {v}")
    print("\nSaved 300-DPI publication figures:")
    print(f"  1. {results_dir / 'shap_top15_features.png'}")
    print(f"  2. {results_dir / 'lime_sample_explanation.png'}")
    print(f"  3. {results_dir / 'eti_assessment.png'}")


if __name__ == "__main__":
    run_xai_and_eti()
