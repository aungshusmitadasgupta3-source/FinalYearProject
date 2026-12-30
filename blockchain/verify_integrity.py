"""Integrity verification and tampering detection utility.

Compares on-chain SHA-256 audit records against recomputed off-chain artifact hashes.
Demonstrates tampering detection strictly on temporary copies — original model
checkpoints and stored explanation artifacts are NEVER modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blockchain.blockchain_logger import BlockchainAuditLogger, DEFAULT_RPC_URL, derive_decision_id
from blockchain.storage import LocalOffChainStorage, get_storage_backend

RESULTS_DIR = REPO_ROOT / "results" / "blockchain"


def verify_model_checkpoint(
    logger: BlockchainAuditLogger,
    storage: LocalOffChainStorage,
    model_name: str,
    run_id: str,
    round_num: int,
    override_path: Optional[Path] = None,
    case_label: str = "original_model_checkpoint",
) -> Dict:
    onchain = logger.get_model_update_by_metadata(model_name, run_id, round_num)
    res = storage.verify_artifact(
        uri=onchain["offChainURI"],
        expected_sha256=onchain["weightsHash"],
        override_path=override_path,
    )
    return {
        "case": case_label,
        "artifact_type": "model_checkpoint",
        "identifier": f"{model_name}:{run_id}:r{round_num}",
        "offchain_uri": onchain["offChainURI"],
        "onchain_sha256": onchain["weightsHash"],
        "recomputed_sha256": res["actual_sha256"],
        "verified": res["verified"],
        "status": res["status"],
        "onchain_timestamp": onchain["timestamp"],
    }


def verify_explanation_artifact(
    logger: BlockchainAuditLogger,
    storage: LocalOffChainStorage,
    decision_id_label: str,
    explanation_uri: Optional[str] = None,
    override_path: Optional[Path] = None,
    case_label: str = "original_explanation_artifact",
) -> Dict:
    did = derive_decision_id(decision_id_label)
    onchain = logger.get_decision(did)
    uri = explanation_uri or onchain["offChainURI"]
    if explanation_uri is None:
        # Derive companion explanation URI if offChainURI points to a decision artifact
        uri_str = onchain["offChainURI"]
        if "/decisions/" in uri_str:
            uri = uri_str.replace("/decisions/", "/explanations/")
    res = storage.verify_artifact(
        uri=uri,
        expected_sha256=onchain["explanationHash"],
        override_path=override_path,
    )
    return {
        "case": case_label,
        "artifact_type": "explanation_artifact",
        "identifier": decision_id_label,
        "offchain_uri": uri,
        "onchain_sha256": onchain["explanationHash"],
        "recomputed_sha256": res["actual_sha256"],
        "verified": res["verified"],
        "status": res["status"],
        "onchain_timestamp": onchain["timestamp"],
    }


def run_verification_suite(
    model_name: str = "mlp",
    run_id: str = "retrospective_audit_v1",
    round_num: int = 15,
    rpc_url: str = DEFAULT_RPC_URL,
    output_csv: Path = RESULTS_DIR / "integrity_verification_results.csv",
) -> List[Dict]:
    logger = BlockchainAuditLogger(rpc_url=rpc_url)
    storage = get_storage_backend("local")
    results: List[Dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Original model checkpoint
        orig_model = verify_model_checkpoint(
            logger, storage, model_name, run_id, round_num,
            case_label="original_model_checkpoint",
        )
        results.append(orig_model)

        # 2. Tampered COPY of model checkpoint
        orig_model_path = storage.resolve_uri(orig_model["offchain_uri"])
        tampered_model_path = tmp / f"tampered_{orig_model_path.name}"
        shutil.copy2(orig_model_path, tampered_model_path)
        with tampered_model_path.open("r+b") as f:
            data = bytearray(f.read(16))
            data[-1] ^= 0xFF
            f.seek(0)
            f.write(data)
        tampered_model = verify_model_checkpoint(
            logger, storage, model_name, run_id, round_num,
            override_path=tampered_model_path,
            case_label="tampered_model_checkpoint_copy",
        )
        results.append(tampered_model)

        # 3 & 4. Explanation artifact (prefer an existing actual decision if logged,
        # otherwise store and log a clearly labeled verification fixture)
        events = logger.get_decision_events()
        decision_label = None
        exp_uri = None
        exp_path = None
        if events:
            # Prefer an actual XAI inference explanation artifact over any synthetic fixture
            ordered_events = sorted(
                events,
                key=lambda e: (1 if "verification_fixture" in e["offchain_uri"] else 0),
            )
            for ev in ordered_events:
                cand_uri = ev["offchain_uri"].replace("/decisions/", "/explanations/")
                if cand_uri.startswith("local://"):
                    cand_path = storage.resolve_uri(cand_uri)
                    if cand_path.is_file():
                        # We can verify directly using event bytes32 id
                        orig_res = storage.verify_artifact(cand_uri, ev["explanation_hash"])
                        results.append({
                            "case": "original_explanation_artifact",
                            "artifact_type": "explanation_artifact",
                            "identifier": ev["decision_id"],
                            "offchain_uri": cand_uri,
                            "onchain_sha256": ev["explanation_hash"],
                            "recomputed_sha256": orig_res["actual_sha256"],
                            "verified": orig_res["verified"],
                            "status": orig_res["status"],
                            "onchain_timestamp": ev["timestamp"],
                        })
                        tampered_exp_path = tmp / f"tampered_{cand_path.name}"
                        parsed = json.loads(cand_path.read_text(encoding="utf-8"))
                        parsed["_tampered_field"] = True
                        tampered_exp_path.write_text(json.dumps(parsed), encoding="utf-8")
                        tamp_res = storage.verify_artifact(
                            cand_uri, ev["explanation_hash"], override_path=tampered_exp_path
                        )
                        results.append({
                            "case": "tampered_explanation_artifact_copy",
                            "artifact_type": "explanation_artifact",
                            "identifier": ev["decision_id"],
                            "offchain_uri": cand_uri,
                            "onchain_sha256": ev["explanation_hash"],
                            "recomputed_sha256": tamp_res["actual_sha256"],
                            "verified": tamp_res["verified"],
                            "status": tamp_res["status"],
                            "onchain_timestamp": ev["timestamp"],
                        })
                        decision_label = ev["decision_id"]
                        break

        if decision_label is None:
            fixture_label = "verification_fixture_explanation_v1"
            dec_payload = {
                "data_source": "synthetic_verification_fixture",
                "sample_id": "verify_0",
                "predicted_class": "DoS",
                "confidence": 0.91,
                "eti_score": 0.82,
                "auto_processed": True,
            }
            exp_payload = {
                "data_source": "synthetic_verification_fixture",
                "note": "Synthetic fixture used solely for integrity/tamper verification test",
                "shap_top_features": {"src_bytes": 0.25, "serror_rate": 0.19},
                "lime_weights": {"src_bytes": 0.22, "serror_rate": 0.18},
            }
            dec_uri, _ = storage.store_json_artifact("decisions", fixture_label, dec_payload)
            exp_uri, _ = storage.store_json_artifact("explanations", fixture_label, exp_payload)
            logger.log_decision(
                decision_id_str=fixture_label,
                decision_payload=dec_payload,
                explanation_payload=exp_payload,
                model_hash_hex=orig_model["onchain_sha256"],
                eti_score=0.82,
                anomaly_type="DoS",
                confidence=0.91,
                offchain_uri=dec_uri,
                skip_if_exists=True,
            )
            results.append(verify_explanation_artifact(
                logger, storage, fixture_label, explanation_uri=exp_uri,
                case_label="original_explanation_artifact_synthetic_fixture",
            ))
            exp_path = storage.resolve_uri(exp_uri)
            tampered_exp_path = tmp / f"tampered_{exp_path.name}"
            parsed = json.loads(exp_path.read_text(encoding="utf-8"))
            parsed["shap_top_features"]["src_bytes"] = 0.99
            tampered_exp_path.write_text(json.dumps(parsed), encoding="utf-8")
            results.append(verify_explanation_artifact(
                logger, storage, fixture_label, explanation_uri=exp_uri,
                override_path=tampered_exp_path,
                case_label="tampered_explanation_artifact_copy_synthetic_fixture",
            ))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case", "artifact_type", "identifier", "offchain_uri",
        "onchain_sha256", "recomputed_sha256", "verified", "status", "onchain_timestamp",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n=== Integrity Verification Results ===")
    for r in results:
        print(f"  [{r['status']:15s}] {r['case']} ({r['identifier']})")
    print(f"[OK] Saved verification results to {output_csv}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify on-chain audit records against off-chain artifacts")
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--run-id", default="retrospective_audit_v1")
    parser.add_argument("--round", type=int, default=15)
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL)
    args = parser.parse_args()
    run_verification_suite(args.model, args.run_id, args.round, args.rpc_url)
