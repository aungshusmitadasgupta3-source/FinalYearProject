import time
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from main import run_federated_experiment

BASE_DIR = Path(__file__).resolve().parent
MODELS_TO_COMPARE = ["mlp", "cnn_gru", "cnn_bilstm", "tabnet"]


def main():
    summary_rows = []

    for model_name in MODELS_TO_COMPARE:
        result = run_federated_experiment(model_name=model_name, num_rounds=5)
        summary_rows.append({
            "Model": result["model"],
            "Accuracy (%)": round(result["accuracy"] * 100, 2),
            "Precision (%)": round(result["precision_weighted"] * 100, 2),
            "Recall (%)": round(result["recall_weighted"] * 100, 2),
            "F1_Weighted (%)": round(result["f1_weighted"] * 100, 2),
            "F1_Macro (%)": round(result["f1_macro"] * 100, 2),
            "Test_Loss": result["test_loss"],
            "Trainable_Params": result["trainable_params"],
            "Time_Sec": result["training_time_sec"],
        })
        time.sleep(2)

    comparison_df = pd.DataFrame(summary_rows)
    out_csv = BASE_DIR / "results" / "model_comparison.csv"
    comparison_df.to_csv(out_csv, index=False)

    print("\n================ FINAL 4-MODEL FEDERATED COMPARISON ================")
    print(comparison_df.to_string(index=False))
    print(f"\nSaved comparison table to: {out_csv}")

    metrics_cols = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1_Weighted (%)", "F1_Macro (%)"]
    comparison_df.set_index("Model")[metrics_cols].plot(
        kind="bar", figsize=(11, 6), width=0.75, edgecolor="black"
    )
    plt.title("Federated NIDS Model Comparison on KDDTest+ (Non-IID α=0.5, 5 Rounds)")
    plt.ylabel("Score (%)")
    plt.ylim(0, 105)
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()

    out_png = BASE_DIR / "results" / "model_comparison.png"
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved comparison chart to: {out_png}")


if __name__ == "__main__":
    main()