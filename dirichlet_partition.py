import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Allow importing preprocess.py from the same folder
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
sys.path.insert(0, str(CURRENT_DIR))

from preprocess import IDX_TO_CLASS

CLIENT_NAMES = [
    "Client 1 (Institution A)",
    "Client 2 (Institution B)",
    "Client 3 (Institution C)",
    "Client 4 (Institution D)",
    "Client 5 (Institution E)"
]


def dirichlet_partition(
    train_csv_path: str = None,
    clients_out_dir: str = None,
    results_dir: str = None,
    num_clients: int = 5,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 50
):
    train_csv_path = train_csv_path or str(BASE_DIR / "dataset" / "processed" / "train_processed.csv")
    clients_out_dir = clients_out_dir or str(BASE_DIR / "dataset" / "clients")
    results_dir = results_dir or str(BASE_DIR / "results")

    os.makedirs(clients_out_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    df = pd.read_csv(train_csv_path)
    rng = np.random.default_rng(seed)
    num_classes = len(IDX_TO_CLASS)

    # Repeat sampling if any client receives too few total records
    while True:
        client_indices = [[] for _ in range(num_clients)]

        for class_idx in range(num_classes):
            class_rows = df.index[df["target"] == class_idx].to_numpy().copy()
            rng.shuffle(class_rows)

            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            split_points = (np.cumsum(proportions) * len(class_rows)).astype(int)[:-1]
            class_splits = np.split(class_rows, split_points)

            for client_id in range(num_clients):
                client_indices[client_id].extend(class_splits[client_id].tolist())

        if min(len(idx) for idx in client_indices) >= min_samples_per_client:
            break

    distribution_records = []
    class_order = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    for client_id in range(num_clients):
        idx = client_indices[client_id]
        rng.shuffle(idx)
        client_df = df.iloc[idx].reset_index(drop=True)

        client_file = os.path.join(clients_out_dir, f"client_{client_id + 1}.csv")
        client_df.to_csv(client_file, index=False)

        counts = client_df["attack_category"].value_counts().to_dict()
        row_summary = {
            "Client": CLIENT_NAMES[client_id],
            "Total_Records": len(client_df),
            "Normal": counts.get("Normal", 0),
            "DoS": counts.get("DoS", 0),
            "Probe": counts.get("Probe", 0),
            "R2L": counts.get("R2L", 0),
            "U2R": counts.get("U2R", 0),
        }
        distribution_records.append(row_summary)

    dist_df = pd.DataFrame(distribution_records)
    dist_csv_path = os.path.join(results_dir, "client_distribution.csv")
    dist_df.to_csv(dist_csv_path, index=False)

    print("\n=== Non-IID Client Data Distribution (Dirichlet alpha = 0.5, seed = 42) ===")
    print(dist_df.to_string(index=False))
    print(f"\nSaved distribution table to: {dist_csv_path}")

    plot_client_distribution(dist_df, class_order, os.path.join(results_dir, "client_distribution.png"))
    return dist_df


def plot_client_distribution(dist_df: pd.DataFrame, class_order: list, save_path: str):
    """Generate and save a stacked bar chart showing Non-IID class distributions."""
    plot_data = dist_df.set_index("Client")[class_order]

    plot_data.plot(
        kind="bar",
        stacked=True,
        figsize=(11, 6),
        colormap="tab10",
        edgecolor="black",
        width=0.6
    )

    plt.title("Non-IID Class Distribution Across 5 Institutions (Dirichlet α = 0.5)", fontsize=13, pad=14)
    plt.xlabel("Federated Clients", fontsize=11)
    plt.ylabel("Number of Network Traffic Records", fontsize=11)
    plt.xticks(rotation=15, ha="right")
    plt.legend(title="Traffic Class", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved stacked bar chart to: {save_path}")


if __name__ == "__main__":
    dirichlet_partition()