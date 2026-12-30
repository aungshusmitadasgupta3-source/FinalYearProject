import json
import os
import sys
from datetime import datetime, timezone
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

from models.mlp_model import compute_sha256, create_model, get_model_parameters, set_model_parameters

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
    """Custom FedAvg strategy that checkpoints global models, logs SHA-256 hashes, and evaluates on KDDTest+."""

    def __init__(
        self,
        model_name: str = "mlp",
        input_dim: int = 122,
        num_rounds: int = 5,
        enable_blockchain: Optional[bool] = None,
        blockchain_run_id: Optional[str] = None,
        blockchain_rpc_url: Optional[str] = None,
        storage_mode: str = "local",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_name = model_name.lower()
        self.input_dim = input_dim
        self.num_rounds = num_rounds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.X_test, self.y_test, _ = load_test_data()
        self.saved_models_dir = BASE_DIR / "saved_models" / self.model_name
        self.results_dir = BASE_DIR / "results"
        os.makedirs(self.saved_models_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        self.metrics_history: List[Dict] = []
        self.model_hashes: List[Dict] = []

        # Optional Step 4 blockchain audit logging (disabled by default for backward compatibility)
        if enable_blockchain is None:
            env_flag = os.environ.get("ENABLE_BLOCKCHAIN_AUDIT", "").strip().lower()
            self.enable_blockchain = env_flag in ("1", "true", "yes")
        else:
            self.enable_blockchain = enable_blockchain
        self.blockchain_run_id = blockchain_run_id or os.environ.get(
            "BLOCKCHAIN_RUN_ID",
            f"fl_run_{self.model_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        )
        self.blockchain_rpc_url = blockchain_rpc_url or os.environ.get("BLOCKCHAIN_RPC_URL")
        self.storage_mode = storage_mode or os.environ.get("BLOCKCHAIN_STORAGE_MODE", "local")
        self.blockchain_audit_log: List[Dict] = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            global_model = create_model(
                model_name=self.model_name, input_dim=self.input_dim, num_classes=5
            ).to(self.device)
            set_model_parameters(global_model, ndarrays)

            ckpt_filename = f"global_model_round_{server_round}.pt"
            ckpt_path = self.saved_models_dir / ckpt_filename
            torch.save(global_model.state_dict(), ckpt_path)

            sha256_digest = compute_sha256(str(ckpt_path))
            self.model_hashes.append({
                "model": self.model_name,
                "round": server_round,
                "model_file": ckpt_filename,
                "sha256": sha256_digest,
            })
            with open(self.saved_models_dir / "model_hashes.json", "w") as f:
                json.dump(self.model_hashes, f, indent=4)

            if self.enable_blockchain:
                self._log_round_to_blockchain(server_round, ckpt_path, sha256_digest)

            eval_metrics = self._evaluate_global_model(global_model, server_round, sha256_digest)
            self.metrics_history.append(eval_metrics)

            metrics_df = pd.DataFrame(self.metrics_history)
            metrics_df.to_csv(self.results_dir / f"metrics_{self.model_name}.csv", index=False)

        return aggregated_parameters, aggregated_metrics

    def _log_round_to_blockchain(self, server_round: int, ckpt_path: Path, sha256_digest: str) -> None:
        """Optional hook to record a newly saved global checkpoint on AuditLogger.sol."""
        try:
            from blockchain.blockchain_logger import BlockchainAuditLogger, save_pending_audit
            from blockchain.storage import LocalOffChainStorage, get_storage_backend
        except Exception as import_exc:
            print(f"[WARNING] Blockchain audit enabled but module import failed: {import_exc}")
            return

        try:
            bc_logger = BlockchainAuditLogger(rpc_url=self.blockchain_rpc_url)
            storage = get_storage_backend(self.storage_mode)
            if isinstance(storage, LocalOffChainStorage):
                offchain_uri, _ = storage.store_model_reference(ckpt_path)
            else:
                offchain_uri = storage.add_file(ckpt_path, pin=True)["uri"]

            receipt_info = bc_logger.log_model_update(
                model_name=self.model_name,
                run_id=self.blockchain_run_id,
                round_num=server_round,
                model_path=ckpt_path,
                expected_sha256=sha256_digest,
                offchain_uri=offchain_uri,
                skip_if_exists=True,
            )
            self.blockchain_audit_log.append(receipt_info)
            print(
                f"  [Blockchain] Status: {receipt_info['status']} | "
                f"Tx: {receipt_info.get('tx_hash')} | Gas: {receipt_info.get('gas_used')}"
            )
        except Exception as exc:
            pending_path = save_pending_audit({
                "kind": "model_update",
                "model_name": self.model_name,
                "run_id": self.blockchain_run_id,
                "round": server_round,
                "model_path": str(ckpt_path),
                "sha256": sha256_digest,
                "storage_mode": self.storage_mode,
                "error": str(exc),
            })
            print(
                f"[WARNING] Blockchain audit logging FAILED for {self.model_name} round {server_round}: {exc}\n"
                f"          Pending record preserved for retry at: {pending_path}"
            )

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

        def _to_scalar_float(value: object) -> float:
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"Expected numeric scalar metric, got {type(value).__name__}")
            if isinstance(value, np.ndarray):
                if value.size != 1:
                    raise ValueError(f"Expected scalar metric, got array of shape {value.shape}")
                scalar = value.item()
                if isinstance(scalar, (bool, np.bool_)) or not isinstance(
                    scalar, (int, float, np.integer, np.floating)
                ):
                    raise TypeError(f"Expected numeric scalar array element, got {type(scalar).__name__}")
                return float(scalar)
            if isinstance(value, (int, float, np.integer, np.floating)):
                return float(value)
            raise TypeError(f"Expected numeric scalar metric, got {type(value).__name__}")

        acc = _to_scalar_float(accuracy_score(y_true, preds))
        prec_weighted = _to_scalar_float(precision_score(y_true, preds, average="weighted", zero_division=0))
        rec_weighted = _to_scalar_float(recall_score(y_true, preds, average="weighted", zero_division=0))
        f1_weighted = _to_scalar_float(f1_score(y_true, preds, average="weighted", zero_division=0))
        f1_macro = _to_scalar_float(f1_score(y_true, preds, average="macro", zero_division=0))

        print(f"\n[{self.model_name.upper()} | Round {server_round}/{self.num_rounds}] KDDTest+ Evaluation:")
        print(f"  Checkpoint : saved_models/{self.model_name}/global_model_round_{server_round}.pt")
        print(f"  SHA-256    : {sha256_digest}")
        print(
            f"  Loss: {loss:.4f} | Accuracy: {acc*100:.2f}% | "
            f"Precision: {prec_weighted*100:.2f}% | Recall: {rec_weighted*100:.2f}% | "
            f"F1 (Weighted): {f1_weighted*100:.2f}% | F1 (Macro): {f1_macro*100:.2f}%"
        )

        if server_round == self.num_rounds:
            print(f"\n=== Final {self.model_name.upper()} Per-Class Report (KDDTest+) ===")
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


def build_strategy(
    model_name: str = "mlp",
    input_dim: int = 122,
    num_rounds: int = 5,
    enable_blockchain: Optional[bool] = None,
    blockchain_run_id: Optional[str] = None,
    blockchain_rpc_url: Optional[str] = None,
    storage_mode: str = "local",
) -> SaveAndEvaluateFedAvg:
    initial_model = create_model(model_name=model_name, input_dim=input_dim, num_classes=5)
    initial_parameters = ndarrays_to_parameters(get_model_parameters(initial_model))

    def fit_config(server_round: int) -> Dict[str, Scalar]:
        """Decay learning rate slightly every 5 rounds for smoother convergence."""
        lr = 1e-3 * (0.7 ** ((server_round - 1) // 5))
        return {"lr": lr}

    return SaveAndEvaluateFedAvg(
        model_name=model_name,
        input_dim=input_dim,
        num_rounds=num_rounds,
        enable_blockchain=enable_blockchain,
        blockchain_run_id=blockchain_run_id,
        blockchain_rpc_url=blockchain_rpc_url,
        storage_mode=storage_mode,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=5,
        min_evaluate_clients=5,
        min_available_clients=5,
        initial_parameters=initial_parameters,
        on_fit_config_fn=fit_config,
    )