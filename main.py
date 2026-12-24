import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import torch
import flwr as fl

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from server.server import build_strategy, load_test_data


def plot_training_metrics(metrics_csv_path: Path, save_path: Path) -> None:
    """Plot Accuracy, Precision, Recall, and F1-score progression across rounds."""
    if not metrics_csv_path.exists():
        return

    df = pd.read_csv(metrics_csv_path)
    plt.figure(figsize=(9, 5))
    plt.plot(df["round"], df["accuracy"] * 100, marker="o", label="Accuracy (%)")
    plt.plot(df["round"], df["precision_weighted"] * 100, marker="s", label="Precision (%)")
    plt.plot(df["round"], df["recall_weighted"] * 100, marker="^", label="Recall (%)")
    plt.plot(df["round"], df["f1_weighted"] * 100, marker="d", label="F1-Score (%)")

    plt.title("Global Model Performance Across Federated Rounds (NSL-KDD, Non-IID α=0.5)")
    plt.xlabel("Communication Round")
    plt.ylabel("Score (%)")
    plt.xticks(df["round"])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved training metrics chart to: {save_path}")


def main():
    torch.manual_seed(42)
    num_clients = 5
    num_rounds = 5
    server_address = "127.0.0.1:8080"

    _, _, input_dim = load_test_data()
    strategy = build_strategy(input_dim=input_dim, num_rounds=num_rounds)

    print("===============================================================")
    print(" Starting Federated Learning NIDS (FedAvg + MLP, Multi-Process) ")
    print(f" Clients: {num_clients} | Rounds: {num_rounds} | Input Features: {input_dim}")
    print("===============================================================")

    # Launch the 5 institutional clients as independent background processes
    client_processes = []
    for client_id in range(1, num_clients + 1):
        client_script = BASE_DIR / "clients" / f"client_{client_id}.py"
        proc = subprocess.Popen(
            [sys.executable, str(client_script)],
            cwd=str(BASE_DIR),
        )
        client_processes.append(proc)
        time.sleep(0.3)

    try:
        # Start the central Flower FedAvg server
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
        )
    finally:
        # Ensure all client processes exit cleanly
        for proc in client_processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

    metrics_csv = BASE_DIR / "results" / "training_metrics.csv"
    curves_png = BASE_DIR / "results" / "training_curves.png"
    plot_training_metrics(metrics_csv, curves_png)

    print("\nFederated training complete! Outputs saved in:")
    print(f"  - Models & Hashes : {BASE_DIR / 'saved_models'}")
    print(f"  - Metrics & Plots : {BASE_DIR / 'results'}")


if __name__ == "__main__":
    main()