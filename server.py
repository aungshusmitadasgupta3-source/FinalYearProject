import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
import flwr as fl
from flwr.common import FitRes, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from models.mlp_model import NIDS_MLP, compute_sha256, get_model_parameters, set_model_parameters

CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_test_data() -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Load the held-out preprocessed KDDTest+ dataset for global evaluation."""
    test_path = BASE_DIR / "dataset" / "processed" / "test_processed.csv"
    df = pd.read_csv(test_path)
    feature_cols = [c for c in df.columns if c not in ("target", "attack_category")]
    X_test = torch.tensor(df[feature_cols].values, dtype=torch.float32)
    y_test = torch.tensor(df["target"].values, dtype=torch.long)
    return X_test, y_test, len(feature_cols)


class SaveAndEvaluateFedAvg(fl.server.strategy.FedAvg):
    """Custom FedAvg strategy that checkpoints global models, computes SHA-256 hashes, and evaluates on KDDTest+."""

    def __init__(self, input_dim: int = 122, num_rounds: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.num_rounds = num_rounds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.X_test, self.y_test, _ = load_test_data()
        self.saved_models_dir = BASE_DIR / "saved_models"
        self.results_dir = BASE_DIR / "results"
        os.makedirs(self.saved_models_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        self.metrics_history: List[Dict] = []
        self.model_hashes: List[Dict] = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        # Perform standard sample-weighted FedAvg aggregation
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            global_model = NIDS_MLP(input_dim=self.input_dim, num_classes=5).to(self.device)
            set_model_parameters(global_model, ndarrays)

            # 1. Save global model checkpoint for this round
            ckpt_filename = f"global_model_round_{server_round}.pt"
            ckpt_path = self.saved_models_dir / ckpt_filename
            torch.save(global_model.state_dict(), ckpt_path)

            # 2. Compute SHA-256 hash for off-chain integrity / future blockchain logging
            sha256_digest = compute_sha256(str(ckpt_path))
            self.model_hashes.append({
                "round": server_round,
                "model_file": ckpt_filename,
                "sha256": sha256_digest
            })
            with open(self.saved_models_dir / "model_hashes.json", "w") as f:
                json.dump(self.model_hashes, f, indent=4)

            # 3. Evaluate global model on held-out KDDTest+
            eval_metrics = self._evaluate_global_model(global_model, server_round, sha256_digest)
            self.metrics_history.append(eval_metrics)

            # Save metrics CSV after every round
            metrics_df = pd.DataFrame(self.metrics_history)
            metrics_df.to_csv(self.results_dir / "training_metrics.csv", index=False)

        return aggregated_parameters, aggregated_metrics

    def _evaluate_global_model(self, model: nn.Module, server_round: int, sha256_digest: str) -> Dict:
        model.eval()
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            X = self.X_test.to(self.device)
            y = self.y_test.to(self.device)
            logits = model(X)
            loss = criterion(logits, y).item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_true = y.cpu().numpy()

        acc = accuracy_score(y_true, preds)
        prec_weighted = precision_score(y_true, preds, average="weighted", zero_division=0)
        rec_weighted = recall_score(y_true, preds, average="weighted", zero_division=0)
        f1_weighted = f1_score(y_true, preds, average="weighted", zero_division=0)
        f1_macro = f1_score(y_true, preds, average="macro", zero_division=0)

        print(f"\n[Round {server_round}/{self.num_rounds}] Global Model Evaluation on KDDTest+:")
        print(f"  Checkpoint : saved_models/global_model_round_{server_round}.pt")
        print(f"  SHA-256    : {sha256_digest}")
        print(
            f"  Loss: {loss:.4f} | Accuracy: {acc*100:.2f}% | "
            f"Precision: {prec_weighted*100:.2f}% | Recall: {rec_weighted*100:.2f}% | "
            f"F1 (Weighted): {f1_weighted*100:.2f}% | F1 (Macro): {f1_macro*100:.2f}%"
        )

        # Print detailed per-class report on the final round
        if server_round == self.num_rounds:
            print("\n=== Final Round Per-Class Classification Report (KDDTest+) ===")
            print(classification_report(y_true, preds, target_names=CLASS_NAMES, digits=4, zero_division=0))

        return {
            "round": server_round,
            "test_loss": round(loss, 4),
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec_weighted, 4),
            "recall_weighted": round(rec_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
            "f1_macro": round(f1_macro, 4),
            "sha256": sha256_digest,
        }


def build_strategy(input_dim: int = 122, num_rounds: int = 5) -> SaveAndEvaluateFedAvg:
    """Initialize global MLP parameters and create the FedAvg strategy."""
    initial_model = NIDS_MLP(input_dim=input_dim, num_classes=5)
    initial_parameters = ndarrays_to_parameters(get_model_parameters(initial_model))

    return SaveAndEvaluateFedAvg(
        input_dim=input_dim,
        num_rounds=num_rounds,
        fraction_fit=1.0,          # Sample all 5 clients each round
        fraction_evaluate=1.0,     # Evaluate across all 5 clients
        min_fit_clients=5,
        min_evaluate_clients=5,
        min_available_clients=5,
        initial_parameters=initial_parameters,
    )