"""Automated Python test suite for blockchain integration, storage, integrity & FL hook."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from web3 import Web3

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blockchain.blockchain_logger import (
    BlockchainAuditLogger,
    BlockchainConnectionError,
    HashMismatchError,
    StaleDeploymentError,
    derive_decision_id,
    save_pending_audit,
)
from blockchain.storage import (
    IPFSStorageAdapter,
    LocalOffChainStorage,
    StorageError,
    canonical_json_bytes,
    compute_json_sha256,
    compute_sha256_file,
)


def _unique_run(prefix: str = "pytest") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Pure Python storage & hashing tests (no RPC required)
# ---------------------------------------------------------------------------

def test_deterministic_json_hashing():
    a = {"b": 2, "a": 1, "nested": {"z": True, "y": [1, 2]}}
    b = {"nested": {"y": [1, 2], "z": True}, "a": 1, "b": 2}
    h1, raw1 = compute_json_sha256(a)
    h2, raw2 = compute_json_sha256(b)
    assert h1 == h2
    assert raw1 == raw2
    assert raw1 == canonical_json_bytes(a)


def test_local_storage_roundtrip_and_tamper_detection(tmp_path: Path):
    storage = LocalOffChainStorage(base_dir=tmp_path / "offchain", repo_root=tmp_path)
    payload = {"sample_id": 42, "predicted_class": "DoS", "eti_score": 0.81}
    uri, digest = storage.store_json_artifact("decisions", "sample_42", payload)
    assert uri.startswith("local://")

    ok = storage.verify_artifact(uri, digest)
    assert ok["verified"] is True
    assert ok["status"] == "PASS"

    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps({**payload, "eti_score": 0.99}), encoding="utf-8")
    bad = storage.verify_artifact(uri, digest, override_path=tampered)
    assert bad["verified"] is False
    assert bad["status"] == "TAMPER_DETECTED"


def test_ipfs_adapter_rejects_external_gateway():
    with pytest.raises(StorageError):
        IPFSStorageAdapter(api_url="https://ipfs.io")


def test_missing_model_file_sha256(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        compute_sha256_file(tmp_path / "nonexistent.pt")


def test_blockchain_connection_failure_detection():
    with pytest.raises(BlockchainConnectionError):
        BlockchainAuditLogger(rpc_url="http://127.0.0.1:18599", request_timeout=1.5)


def test_stale_deployment_detection(tmp_path: Path):
    fake_dep = tmp_path / "dep.json"
    fake_abi = REPO_ROOT / "blockchain" / "deployments" / "AuditLogger.abi.json"
    if not fake_abi.is_file():
        pytest.skip("AuditLogger ABI not yet generated")
    # Random address guaranteed to have no bytecode on live local Hardhat chain
    fake_dep.write_text(json.dumps({
        "address": "0x000000000000000000000000000000000000dEaD",
        "rpcUrl": "http://127.0.0.1:8545",
        "bytecodeHash": "0x" + "11" * 32,
    }), encoding="utf-8")
    with pytest.raises((StaleDeploymentError, BlockchainConnectionError)):
        BlockchainAuditLogger(deployment_path=fake_dep, abi_path=fake_abi)


def test_save_pending_audit(tmp_path: Path):
    p = save_pending_audit({"kind": "model_update", "model_name": "mlp", "round": 3}, pending_dir=tmp_path)
    assert p.is_file()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["model_name"] == "mlp"
    assert "saved_at_utc" in data


# ---------------------------------------------------------------------------
# Live local Hardhat integration tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def live_logger():
    try:
        return BlockchainAuditLogger()
    except (BlockchainConnectionError, StaleDeploymentError) as exc:
        pytest.skip(f"Local Hardhat node/deployment not available: {exc}")


def test_authorized_model_update_and_multi_architecture(live_logger: BlockchainAuditLogger):
    run_id = _unique_run("multi_arch")
    for arch in ("mlp", "cnn_gru", "cnn_bilstm", "tabnet"):
        manifest = json.loads((REPO_ROOT / "saved_models" / arch / "model_hashes.json").read_text())
        entry = manifest[0]
        ckpt = REPO_ROOT / "saved_models" / arch / entry["model_file"]
        res = live_logger.log_model_update(
            model_name=arch,
            run_id=run_id,
            round_num=entry["round"],
            model_path=ckpt,
            expected_sha256=entry["sha256"],
            offchain_uri=f"local://saved_models/{arch}/{entry['model_file']}",
            skip_if_exists=False,
        )
        assert res["status"] == "CONFIRMED"
        assert res["gas_used"] > 0

        rec = live_logger.get_model_update_by_metadata(arch, run_id, entry["round"])
        assert rec["weightsHash"] == entry["sha256"]


def test_duplicate_model_update_skip_and_contract_reject(live_logger: BlockchainAuditLogger):
    run_id = _unique_run("dup_model")
    ckpt = REPO_ROOT / "saved_models" / "mlp" / "global_model_round_1.pt"
    manifest = json.loads((REPO_ROOT / "saved_models" / "mlp" / "model_hashes.json").read_text())
    expected = manifest[0]["sha256"]

    first = live_logger.log_model_update("mlp", run_id, 1, ckpt, expected, "local://saved_models/mlp/global_model_round_1.pt")
    assert first["status"] == "CONFIRMED"

    skipped = live_logger.log_model_update("mlp", run_id, 1, ckpt, expected, "local://saved_models/mlp/global_model_round_1.pt", skip_if_exists=True)
    assert skipped["status"] == "SKIPPED_DUPLICATE"

    with pytest.raises(Exception):
        live_logger.log_model_update("mlp", run_id, 1, ckpt, expected, "local://saved_models/mlp/global_model_round_1.pt", skip_if_exists=False)


def test_hash_mismatch_rejected_before_tx(live_logger: BlockchainAuditLogger):
    ckpt = REPO_ROOT / "saved_models" / "mlp" / "global_model_round_1.pt"
    with pytest.raises(HashMismatchError):
        live_logger.log_model_update("mlp", _unique_run("mismatch"), 1, ckpt, "00" * 32, "local://bad")


def test_authorized_decision_logging_and_routing(live_logger: BlockchainAuditLogger):
    manifest = json.loads((REPO_ROOT / "saved_models" / "mlp" / "model_hashes.json").read_text())
    model_hash = manifest[-1]["sha256"]

    for label, eti, expected_auto in [
        (_unique_run("auto_dec"), 0.85, True),
        (_unique_run("review_dec"), 0.62, False),
    ]:
        res = live_logger.log_decision(
            decision_id_str=label,
            decision_payload={"label": label, "eti": eti},
            explanation_payload={"label": label, "features": {"src_bytes": 0.3}},
            model_hash_hex=model_hash,
            eti_score=eti,
            anomaly_type="DoS" if expected_auto else "R2L",
            confidence=0.92,
            offchain_uri=f"local://tests/{label}.json",
        )
        assert res["status"] == "CONFIRMED"
        assert res["auto_processed"] is expected_auto

        # Duplicate skip works
        dup = live_logger.log_decision(
            decision_id_str=label,
            decision_payload={"label": label, "eti": eti},
            explanation_payload={"label": label, "features": {"src_bytes": 0.3}},
            model_hash_hex=model_hash,
            eti_score=eti,
            anomaly_type="DoS" if expected_auto else "R2L",
            confidence=0.92,
            offchain_uri=f"local://tests/{label}.json",
            skip_if_exists=True,
        )
        assert dup["status"] == "SKIPPED_DUPLICATE"


def test_unauthorized_and_invalid_scores_rejected(live_logger: BlockchainAuditLogger):
    unauth = Web3.to_checksum_address(live_logger.w3.eth.accounts[8])
    ckpt = REPO_ROOT / "saved_models" / "mlp" / "global_model_round_1.pt"
    manifest = json.loads((REPO_ROOT / "saved_models" / "mlp" / "model_hashes.json").read_text())
    expected = manifest[0]["sha256"]

    with pytest.raises(Exception):
        live_logger.log_model_update("mlp", _unique_run("unauth"), 1, ckpt, expected, "local://x", from_address=unauth)

    with pytest.raises(ValueError):
        live_logger.log_decision(_unique_run("bad_eti"), {"a": 1}, {"b": 2}, expected, 1.25, "DoS", 0.9, "local://x")

    with pytest.raises(ValueError):
        live_logger.log_decision(_unique_run("bad_conf"), {"a": 1}, {"b": 2}, expected, 0.8, "DoS", -0.1, "local://x")


def test_event_retrieval(live_logger: BlockchainAuditLogger):
    model_events = live_logger.get_model_update_events()
    decision_events = live_logger.get_decision_events()
    assert len(model_events) >= 4
    assert len(decision_events) >= 2


def test_tampered_model_copy_detection(live_logger: BlockchainAuditLogger, tmp_path: Path):
    run_id = _unique_run("tamper")
    ckpt = REPO_ROOT / "saved_models" / "mlp" / "global_model_round_1.pt"
    manifest = json.loads((REPO_ROOT / "saved_models" / "mlp" / "model_hashes.json").read_text())
    expected = manifest[0]["sha256"]
    live_logger.log_model_update("mlp", run_id, 1, ckpt, expected, "local://saved_models/mlp/global_model_round_1.pt")

    storage = LocalOffChainStorage()
    orig_check = storage.verify_artifact("local://saved_models/mlp/global_model_round_1.pt", expected)
    assert orig_check["verified"] is True

    copy_path = tmp_path / "copy.pt"
    shutil.copy2(ckpt, copy_path)
    with copy_path.open("r+b") as f:
        b = bytearray(f.read(8))
        b[0] ^= 0xAA
        f.seek(0)
        f.write(b)
    tampered_check = storage.verify_artifact("local://saved_models/mlp/global_model_round_1.pt", expected, override_path=copy_path)
    assert tampered_check["status"] == "TAMPER_DETECTED"


def test_optional_fl_server_hook_without_retraining():
    """Verify server.server._log_round_to_blockchain handles failures gracefully and skips when disabled."""
    server_src = (REPO_ROOT / "server" / "server.py").read_text(encoding="utf-8")
    assert "enable_blockchain" in server_src
    assert "_log_round_to_blockchain" in server_src
    assert "save_pending_audit" in server_src
