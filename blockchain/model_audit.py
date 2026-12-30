"""Retrospective auditing script for all existing saved model checkpoints.

Discovers saved_models/*/model_hashes.json, verifies every checkpoint's SHA-256
against its actual file bytes, and logs each round in numerical order on-chain.
Note: Blockchain timestamps reflect retrospective audit submission time, NOT the
original Federated Learning training time.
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

RESULTS_DIR = REPO_ROOT / "results" / "blockchain"


def discover_manifests(saved_models_dir: Path) -> List[Path]:
    return sorted(saved_models_dir.glob("*/model_hashes.json"))


def audit_existing_models(
    run_id: str = "retrospective_audit_v1",
    rpc_url: str = DEFAULT_RPC_URL,
    storage_mode: str = "local",
    output_csv: Path = RESULTS_DIR / "model_audit_logs.csv",
) -> List[Dict]:
    saved_models_dir = REPO_ROOT / "saved_models"
    manifests = discover_manifests(saved_models_dir)
    if not manifests:
        raise FileNotFoundError(f"No model_hashes.json manifests found under {saved_models_dir}")

    logger = BlockchainAuditLogger(rpc_url=rpc_url)
    storage = get_storage_backend(storage_mode)
    records: List[Dict] = []

    print(f"\n=== Retrospective Model Checkpoint Audit (run_id={run_id}) ===")
    print(f"Found {len(manifests)} architecture manifests | storage={storage.mode}")

    for manifest_path in manifests:
        model_dir = manifest_path.parent
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries_sorted = sorted(entries, key=lambda e: int(e["round"]))
        arch = model_dir.name
        print(f"\n--- Architecture: {arch.upper()} ({len(entries_sorted)} checkpoints) ---")

        for entry in entries_sorted:
            round_num = int(entry["round"])
            model_name = entry.get("model", arch).lower()
            model_file = entry["model_file"]
            expected_sha256 = entry["sha256"]
            ckpt_path = model_dir / model_file

            if isinstance(storage, LocalOffChainStorage):
                offchain_uri, _ = storage.store_model_reference(ckpt_path)
            else:
                upload_info = storage.add_file(ckpt_path, pin=True)
                offchain_uri = upload_info["uri"]

            result = logger.log_model_update(
                model_name=model_name,
                run_id=run_id,
                round_num=round_num,
                model_path=ckpt_path,
                expected_sha256=expected_sha256,
                offchain_uri=offchain_uri,
                skip_if_exists=True,
            )
            result["audit_type"] = "retrospective"
            result["storage_mode"] = storage.mode
            result["model_file"] = model_file
            result["audit_recorded_utc"] = datetime.now(timezone.utc).isoformat()
            records.append(result)

            print(
                f"  Round {round_num:2d}: {result['status']:17s} | "
                f"gas={result['gas_used']:7d} | latency={result['latency_ms']:6.2f} ms | "
                f"sha256={expected_sha256[:12]}..."
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "audit_type",
        "storage_mode",
        "model_name",
        "run_id",
        "round",
        "model_file",
        "sha256",
        "offchain_uri",
        "checkpoint_key",
        "tx_hash",
        "block_number",
        "gas_used",
        "effective_gas_price_wei",
        "latency_ms",
        "timestamp",
        "logger",
        "status",
        "duplicate_skipped",
        "audit_recorded_utc",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({k: row.get(k) for k in fieldnames})

    confirmed = sum(1 for r in records if r["status"] == "CONFIRMED")
    skipped = sum(1 for r in records if r["status"] == "SKIPPED_DUPLICATE")
    print(f"\n[OK] Audit complete: total={len(records)}, confirmed={confirmed}, skipped_duplicates={skipped}")
    print(f"[OK] Saved audit log to {output_csv}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit all existing model checkpoints on AuditLogger")
    parser.add_argument("--run-id", default="retrospective_audit_v1")
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL)
    parser.add_argument("--storage-mode", default="local", choices=["local", "ipfs"])
    args = parser.parse_args()
    audit_existing_models(run_id=args.run_id, rpc_url=args.rpc_url, storage_mode=args.storage_mode)
