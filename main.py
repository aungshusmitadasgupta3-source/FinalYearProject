import argparse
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

from models.mlp_model import create_model
from server.server import build_strategy, load_test_data

DEFAULT_MODEL = "mlp"


def plot_training_metrics(metrics_csv_path: Path, save_path: Path, model_name: str) -> None:
    if not metrics_csv_path.exists():
        return

    df = pd.read_csv(metrics_csv_path)
    plt.figure(figsize=(9, 5))
    plt.plot(df["round"], df["accuracy"] * 100, marker="o", label="Accuracy (%)")
    plt.plot(df["round"], df["precision_weighted"] * 100, marker="s", label="Precision (%)")
    plt.plot(df["round"], df["recall_weighted"] * 100, marker="^", label="Recall (%)")
    plt.plot(df["round"], df["f1_weighted"] * 100, marker="d", label="F1-Score (%)")

    plt.title(f"Global {model_name.upper()} Performance Across Rounds (NSL-KDD, Non-IID α=0.5)")
    plt.xlabel("Communication Round")
    plt.ylabel("Score (%)")
    plt.xticks(df["round"])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_federated_experiment(
    model_name: str = DEFAULT_MODEL,
    num_rounds: int = 5,
    enable_blockchain: bool = False,
    blockchain_run_id: str | None = None,
    blockchain_rpc_url: str | None = None,
    storage_mode: str = "local",
) -> dict:
    torch.manual_seed(42)
    num_clients = 5
    server_address = "127.0.0.1:8080"

    _, _, input_dim = load_test_data()
    sample_model = create_model(model_name=model_name, input_dim=input_dim, num_classes=5)
    total_params = sum(p.numel() for p in sample_model.parameters() if p.requires_grad)

    strategy = build_strategy(
        model_name=model_name,
        input_dim=input_dim,
        num_rounds=num_rounds,
        enable_blockchain=enable_blockchain,
        blockchain_run_id=blockchain_run_id,
        blockchain_rpc_url=blockchain_rpc_url,
        storage_mode=storage_mode,
    )

    print("\n=====================================================================")
    print(f" Federated NIDS | Model: {model_name.upper()} | Trainable Params: {total_params:,}")
    print(f" Clients: {num_clients} | Rounds: {num_rounds} | Input Features: {input_dim}")
    print("=====================================================================")

    start_time = time.time()
    client_processes = []
    for client_id in range(1, num_clients + 1):
        client_script = BASE_DIR / "clients" / f"client_{client_id}.py"
        proc = subprocess.Popen(
            [sys.executable, str(client_script), "--model", model_name],
            cwd=str(BASE_DIR),
        )
        client_processes.append(proc)
        time.sleep(0.3)

    try:
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
        )
    finally:
        for proc in client_processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

    elapsed_sec = round(time.time() - start_time, 2)
    metrics_csv = BASE_DIR / "results" / f"metrics_{model_name.lower()}.csv"
    curves_png = BASE_DIR / "results" / f"curves_{model_name.lower()}.png"
    plot_training_metrics(metrics_csv, curves_png, model_name)

    final_row = pd.read_csv(metrics_csv).iloc[-1].to_dict()
    final_row["model"] = model_name.upper()
    final_row["trainable_params"] = total_params
    final_row["training_time_sec"] = elapsed_sec
    return final_row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        choices=["mlp", "cnn_gru", "cnn_bilstm", "tabnet"],
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--enable-blockchain",
        action="store_true",
        help="Optionally log newly saved global checkpoints to AuditLogger.sol",
    )
    parser.add_argument("--blockchain-run-id", type=str, default=None)
    parser.add_argument("--blockchain-rpc-url", type=str, default=None)
    parser.add_argument("--storage-mode", type=str, default="local", choices=["local", "ipfs"])
    args = parser.parse_args()

    run_federated_experiment(
        model_name=args.model,
        num_rounds=args.rounds,
        enable_blockchain=args.enable_blockchain,
        blockchain_run_id=args.blockchain_run_id,
        blockchain_rpc_url=args.blockchain_rpc_url,
        storage_mode=args.storage_mode,
    )