"""Log actual per-sample XAI/ETI inference decisions to AuditLogger.sol.

Reads JSONL records exported by xai_eti.py (results/xai_per_sample_records.jsonl),
stores deterministic canonical decision and explanation JSON artifacts separately
in off-chain storage, and logs both auto-processed (ETI >= 0.75) and human-review
(ETI < 0.75) predictions on-chain.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blockchain.blockchain_logger import BlockchainAuditLogger, DEFAULT_RPC_URL
from blockchain.storage import LocalOffChainStorage, get_storage_backend

DEFAULT_RECORDS_PATH = REPO_ROOT / "results" / "xai_per_sample_records.jsonl"
RESULTS_DIR = REPO_ROOT / "results" / "blockchain"


def audit_decisions_from_jsonl(
    records_path: Path = DEFAULT_RECORDS_PATH,
    rpc_url: str = DEFAULT_RPC_URL,
    storage_mode: str = "local",
    output_csv: Path = RESULTS_DIR / "decision_audit_logs.csv",
    max_records: int | None = None,
) -> List[Dict]:
    if not records_path.is_file():
        raise FileNotFoundError(
            f"Per-sample XAI inference records not found at {records_path}. "
            "Run `python xai_eti.py` first to generate actual SHAP/LIME/ETI records."
        )

    lines = [ln.strip() for ln in records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_records is not None:
        lines = lines[:max_records]

    logger = BlockchainAuditLogger(rpc_url=rpc_url)
    storage = get_storage_backend(storage_mode)
    logged: List[Dict] = []

    print(f"\n=== Logging Actual XAI/ETI Decisions ({len(lines)} records) ===")
    for idx, line in enumerate(lines, start=1):
        rec = json.loads(line)
        sample_id = rec["sample_id"]
        model_name = rec["model_architecture"]
        round_num = int(rec["model_round"])
        model_hash = rec["model_checkpoint_hash"]
        pred_class = rec["predicted_class"]
        confidence = float(rec["prediction_confidence"])
        eti_score = float(rec["eti_score"])
        decision_id_label = f"{model_name}_r{round_num}_sample_{sample_id}"

        decision_payload = {
            "data_source": rec.get("data_source", "actual_xai_inference"),
            "decision_id_label": decision_id_label,
            "sample_id": sample_id,
            "model_architecture": model_name,
            "model_round": round_num,
            "model_checkpoint_hash": model_hash,
            "predicted_class": pred_class,
            "prediction_confidence": confidence,
            "actual_class": rec.get("actual_class"),
            "eti_score": eti_score,
            "eti_threshold": rec.get("eti_threshold", 0.75),
            "decision_status": rec["decision_status"],
        }

        explanation_payload = {
            "data_source": rec.get("data_source", "actual_xai_inference"),
            "decision_id_label": decision_id_label,
            "sample_id": sample_id,
            "model_checkpoint_hash": model_hash,
            "eti_components": rec["eti_components"],
            "eti_score": eti_score,
            "shap_explanation": rec["shap_explanation"],
            "lime_explanation": rec["lime_explanation"],
        }

        if isinstance(storage, LocalOffChainStorage):
            dec_uri, _ = storage.store_json_artifact("decisions", decision_id_label, decision_payload)
            exp_uri, _ = storage.store_json_artifact("explanations", decision_id_label, explanation_payload)
        else:
            from blockchain.storage import canonical_json_bytes
            dec_uri = storage.add_bytes(canonical_json_bytes(decision_payload), f"{decision_id_label}.dec.json")["uri"]
            exp_uri = storage.add_bytes(canonical_json_bytes(explanation_payload), f"{decision_id_label}.exp.json")["uri"]

        res = logger.log_decision(
            decision_id_str=decision_id_label,
            decision_payload=decision_payload,
            explanation_payload=explanation_payload,
            model_hash_hex=model_hash,
            eti_score=eti_score,
            anomaly_type=pred_class,
            confidence=confidence,
            offchain_uri=dec_uri,
            skip_if_exists=True,
        )
        res["data_source"] = decision_payload["data_source"]
        res["sample_id"] = sample_id
        res["model_architecture"] = model_name
        res["model_round"] = round_num
        res["actual_class"] = rec.get("actual_class")
        res["fidelity_score"] = rec["eti_components"].get("fidelity")
        res["stability_score"] = rec["eti_components"].get("stability")
        res["consistency_score"] = rec["eti_components"].get("consistency")
        res["decision_status"] = rec["decision_status"]
        res["explanation_uri"] = exp_uri
        res["logged_at_utc"] = datetime.now(timezone.utc).isoformat()
        logged.append(res)

        if idx % 10 == 0 or idx == len(lines):
            print(f"  Logged {idx}/{len(lines)} decisions (last: {pred_class}, ETI={eti_score:.4f}, auto={res['auto_processed']})")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "data_source", "decision_id_label", "decision_id", "sample_id",
        "model_architecture", "model_round", "model_hash", "actual_class",
        "anomaly_type", "confidence", "confidence_scaled",
        "fidelity_score", "stability_score", "consistency_score",
        "eti_score", "eti_scaled", "auto_processed", "decision_status",
        "decision_hash", "explanation_hash", "offchain_uri", "explanation_uri",
        "tx_hash", "block_number", "gas_used", "latency_ms", "timestamp",
        "status", "duplicate_skipped", "logged_at_utc",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in logged:
            writer.writerow({k: row.get(k) for k in fieldnames})

    auto_count = sum(1 for r in logged if r["auto_processed"])
    review_count = len(logged) - auto_count
    print(f"[OK] Decision audit complete: total={len(logged)}, auto_processed={auto_count}, human_review={review_count}")
    print(f"[OK] Saved decision audit log to {output_csv}")
    return logged


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log actual per-sample XAI/ETI decisions on-chain")
    parser.add_argument("--input", type=Path, default=DEFAULT_RECORDS_PATH)
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL)
    parser.add_argument("--storage-mode", default="local", choices=["local", "ipfs"])
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()
    audit_decisions_from_jsonl(args.input, args.rpc_url, args.storage_mode, max_records=args.max_records)
