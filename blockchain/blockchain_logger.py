"""Reusable Web3.py integration client for the AuditLogger smart contract."""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from web3 import Web3
from web3.exceptions import ContractLogicError

from blockchain.storage import compute_json_sha256, compute_sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RPC_URL = "http://127.0.0.1:8545"
DEFAULT_CHAIN_ID = 31337
DEFAULT_DEPLOYMENTS_DIR = REPO_ROOT / "blockchain" / "deployments"
DEFAULT_DEPLOYMENT_FILE = DEFAULT_DEPLOYMENTS_DIR / "AuditLogger.deployment.json"
DEFAULT_ABI_FILE = DEFAULT_DEPLOYMENTS_DIR / "AuditLogger.abi.json"
DEFAULT_PENDING_DIR = REPO_ROOT / "blockchain" / "pending_audits"

SCORE_SCALE = 10000
DEFAULT_ETI_THRESHOLD = 0.75
VALID_ANOMALY_TYPES = ("Normal", "DoS", "Probe", "R2L", "U2R")


class BlockchainAuditError(RuntimeError):
    """Base error for blockchain audit operations."""


class BlockchainConnectionError(BlockchainAuditError):
    """Raised when the RPC node cannot be reached or chain ID mismatches."""


class StaleDeploymentError(BlockchainAuditError):
    """Raised when saved deployment metadata does not match the live chain."""


class HashMismatchError(BlockchainAuditError):
    """Raised when a model file's SHA-256 differs from its manifest."""


def sha256_hex_to_bytes32(hex_digest: str) -> bytes:
    """Convert a 64-char SHA-256 hex digest into 32 bytes."""
    clean = hex_digest.lower().removeprefix("0x")
    if len(clean) != 64:
        raise ValueError(f"Expected 64-char hex digest for bytes32, got length {len(clean)}")
    return bytes.fromhex(clean)


def bytes32_to_hex(value: bytes) -> str:
    """Convert bytes32 to lowercase 64-char hex without 0x prefix."""
    return value.hex().lower()


def scale_score(score: float, field_name: str = "score") -> int:
    """Scale a normalized score in [0.0, 1.0] to fixed-point integer [0, 10000]."""
    if score is None or not (0.0 <= float(score) <= 1.0):
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {score}")
    return int(round(float(score) * SCORE_SCALE))


def derive_decision_id(label: str) -> bytes:
    """Deterministically derive a bytes32 decisionId from a string identifier."""
    return hashlib.sha256(label.encode("utf-8")).digest()


def save_pending_audit(record: Dict[str, Any], pending_dir: Path | str = DEFAULT_PENDING_DIR) -> Path:
    """Persist a failed audit payload for safe retry later."""
    out_dir = Path(pending_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    kind = record.get("kind", "audit")
    suffix = f"{record.get('model_name', 'x')}_r{record.get('round', 0)}_{ts}"
    path = out_dir / f"pending_{kind}_{suffix}.json"
    record = dict(record)
    record["saved_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


class BlockchainAuditLogger:
    """Client wrapper for AuditLogger.sol deployed on a local Hardhat chain."""

    def __init__(
        self,
        rpc_url: Optional[str] = None,
        deployment_path: Path | str = DEFAULT_DEPLOYMENT_FILE,
        abi_path: Path | str = DEFAULT_ABI_FILE,
        expected_chain_id: int = DEFAULT_CHAIN_ID,
        account_index: int = 0,
        private_key: Optional[str] = None,
        request_timeout: float = 15.0,
    ):
        self.deployment_path = Path(deployment_path)
        self.abi_path = Path(abi_path)
        self.expected_chain_id = expected_chain_id
        self.private_key = private_key or os.environ.get("AUDIT_PRIVATE_KEY")

        self.deployment = self._load_json(self.deployment_path, "deployment metadata")
        self.abi = self._load_json(self.abi_path, "contract ABI")
        self.rpc_url = rpc_url or os.environ.get("BLOCKCHAIN_RPC_URL") or self.deployment.get("rpcUrl", DEFAULT_RPC_URL)
        self.contract_address = Web3.to_checksum_address(self.deployment["address"])

        self.w3 = Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": request_timeout}))
        self._verify_connection()
        self._verify_deployment_not_stale()

        self.contract = self.w3.eth.contract(address=self.contract_address, abi=self.abi)

        if self.private_key:
            self.account = self.w3.eth.account.from_key(self.private_key).address
        else:
            accounts = self.w3.eth.accounts
            if not accounts:
                raise BlockchainConnectionError("No unlocked accounts available on RPC node.")
            self.account = Web3.to_checksum_address(accounts[account_index])

        self.eti_threshold_scaled: int = int(self.contract.functions.etiThreshold().call())

    @staticmethod
    def _load_json(path: Path, description: str) -> Any:
        if not path.is_file():
            raise StaleDeploymentError(
                f"Missing {description} file: {path}. Deploy AuditLogger first."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def _verify_connection(self) -> None:
        try:
            connected = self.w3.is_connected()
        except Exception as exc:
            raise BlockchainConnectionError(f"Failed to connect to RPC {self.rpc_url}: {exc}") from exc
        if not connected:
            raise BlockchainConnectionError(
                f"Cannot reach Ethereum RPC at {self.rpc_url}. Start the local Hardhat node first."
            )
        actual_chain_id = int(self.w3.eth.chain_id)
        if actual_chain_id != self.expected_chain_id:
            raise BlockchainConnectionError(
                f"Chain ID mismatch: expected {self.expected_chain_id}, got {actual_chain_id}"
            )

    def _verify_deployment_not_stale(self) -> None:
        code = self.w3.eth.get_code(self.contract_address)
        if not code or code == b"":
            raise StaleDeploymentError(
                f"Stale deployment detected: no bytecode at {self.contract_address}. "
                "The local Hardhat blockchain was likely restarted. Redeploy AuditLogger."
            )
        live_bytecode_hash = Web3.keccak(code).hex()
        saved_bytecode_hash = self.deployment.get("bytecodeHash", "")
        if saved_bytecode_hash:
            norm_live = "0x" + live_bytecode_hash.lower().removeprefix("0x")
            norm_saved = "0x" + saved_bytecode_hash.lower().removeprefix("0x")
            if norm_live != norm_saved:
                raise StaleDeploymentError(
                    f"Stale deployment detected: bytecode hash mismatch at {self.contract_address}. "
                    f"Expected {norm_saved}, found {norm_live}. Redeploy AuditLogger."
                )

    def _send_tx(self, tx_fn, from_address: Optional[str] = None, private_key: Optional[str] = None, retries: int = 2) -> Tuple[Any, float]:
        sender = Web3.to_checksum_address(from_address) if from_address else self.account
        pk = private_key or (self.private_key if sender == self.account else None)

        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                t0 = time.perf_counter()
                if pk:
                    nonce = self.w3.eth.get_transaction_count(sender, "pending")
                    tx = tx_fn.build_transaction({
                        "from": sender,
                        "nonce": nonce,
                        "chainId": self.expected_chain_id,
                    })
                    signed = self.w3.eth.account.sign_transaction(tx, private_key=pk)
                    tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
                else:
                    tx_hash = tx_fn.transact({"from": sender})
                receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=60)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if receipt.status != 1:
                    raise BlockchainAuditError(f"Transaction reverted: {tx_hash.hex()}")
                return receipt, latency_ms
            except ContractLogicError:
                raise
            except ValueError as exc:
                # Contract revert surfaced via RPC should not be retried blindly
                if "revert" in str(exc).lower() or "custom error" in str(exc).lower():
                    raise
                last_err = exc
            except Exception as exc:
                last_err = exc
            if attempt < retries:
                time.sleep(0.2 * (attempt + 1))
        raise BlockchainAuditError(f"Transaction failed after {retries + 1} attempts: {last_err}")

    def compute_checkpoint_key(self, model_name: str, run_id: str, round_num: int) -> bytes:
        return self.contract.functions.computeCheckpointKey(model_name, run_id, int(round_num)).call()

    def model_update_exists(self, model_name: str, run_id: str, round_num: int) -> bool:
        key = self.compute_checkpoint_key(model_name, run_id, round_num)
        return bool(self.contract.functions.modelUpdateExists(key).call())

    def decision_exists(self, decision_id: bytes) -> bool:
        return bool(self.contract.functions.decisionExists(decision_id).call())

    def log_model_update(
        self,
        model_name: str,
        run_id: str,
        round_num: int,
        model_path: Path | str,
        expected_sha256: str,
        offchain_uri: str,
        skip_if_exists: bool = True,
        from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify model checkpoint SHA-256 against manifest and log it on-chain."""
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint missing: {path}")

        actual_sha256 = compute_sha256_file(path)
        manifest_sha256 = expected_sha256.lower().removeprefix("0x")
        if actual_sha256 != manifest_sha256:
            raise HashMismatchError(
                f"SHA-256 mismatch for {path}: manifest={manifest_sha256}, actual={actual_sha256}"
            )

        checkpoint_key = self.compute_checkpoint_key(model_name, run_id, int(round_num))
        if skip_if_exists and self.contract.functions.modelUpdateExists(checkpoint_key).call():
            existing = self.get_model_update(checkpoint_key)
            return {
                "model_name": model_name,
                "run_id": run_id,
                "round": int(round_num),
                "sha256": actual_sha256,
                "offchain_uri": existing["offChainURI"],
                "checkpoint_key": "0x" + checkpoint_key.hex(),
                "tx_hash": None,
                "block_number": None,
                "gas_used": 0,
                "effective_gas_price_wei": 0,
                "latency_ms": 0.0,
                "timestamp": existing["timestamp"],
                "logger": existing["logger"],
                "status": "SKIPPED_DUPLICATE",
                "duplicate_skipped": True,
            }

        weights_bytes32 = sha256_hex_to_bytes32(actual_sha256)
        tx_fn = self.contract.functions.logModelUpdate(
            model_name,
            run_id,
            int(round_num),
            weights_bytes32,
            offchain_uri,
        )
        receipt, latency_ms = self._send_tx(tx_fn, from_address=from_address)
        block = self.w3.eth.get_block(receipt.blockNumber)

        return {
            "model_name": model_name,
            "run_id": run_id,
            "round": int(round_num),
            "sha256": actual_sha256,
            "offchain_uri": offchain_uri,
            "checkpoint_key": "0x" + checkpoint_key.hex(),
            "tx_hash": "0x" + receipt.transactionHash.hex().removeprefix("0x"),
            "block_number": int(receipt.blockNumber),
            "gas_used": int(receipt.gasUsed),
            "effective_gas_price_wei": int(getattr(receipt, "effectiveGasPrice", 0) or 0),
            "latency_ms": round(latency_ms, 3),
            "timestamp": int(block["timestamp"]),
            "logger": self.account if from_address is None else Web3.to_checksum_address(from_address),
            "status": "CONFIRMED",
            "duplicate_skipped": False,
        }

    def log_decision(
        self,
        decision_id_str: str,
        decision_payload: Dict[str, Any],
        explanation_payload: Dict[str, Any],
        model_hash_hex: str,
        eti_score: float,
        anomaly_type: str,
        confidence: float,
        offchain_uri: str,
        skip_if_exists: bool = True,
        from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Hash decision & explanation deterministically and log on-chain."""
        if anomaly_type not in VALID_ANOMALY_TYPES:
            raise ValueError(f"Unsupported anomaly_type '{anomaly_type}'. Must be one of {VALID_ANOMALY_TYPES}")

        eti_scaled = scale_score(eti_score, "eti_score")
        conf_scaled = scale_score(confidence, "confidence")
        auto_processed = eti_scaled >= self.eti_threshold_scaled

        decision_hash_hex, _ = compute_json_sha256(decision_payload)
        explanation_hash_hex, _ = compute_json_sha256(explanation_payload)
        decision_id = derive_decision_id(decision_id_str)

        if skip_if_exists and self.decision_exists(decision_id):
            existing = self.get_decision(decision_id)
            return {
                "decision_id_label": decision_id_str,
                "decision_id": "0x" + decision_id.hex(),
                "decision_hash": existing["decisionHash"],
                "explanation_hash": existing["explanationHash"],
                "model_hash": existing["modelHash"],
                "eti_score": existing["etiScore"] / SCORE_SCALE,
                "eti_scaled": existing["etiScore"],
                "anomaly_type": existing["anomalyType"],
                "confidence": existing["confidence"] / SCORE_SCALE,
                "confidence_scaled": existing["confidence"],
                "auto_processed": existing["autoProcessed"],
                "offchain_uri": existing["offChainURI"],
                "tx_hash": None,
                "block_number": None,
                "gas_used": 0,
                "latency_ms": 0.0,
                "timestamp": existing["timestamp"],
                "status": "SKIPPED_DUPLICATE",
                "duplicate_skipped": True,
            }

        tx_fn = self.contract.functions.logDecision(
            decision_id,
            sha256_hex_to_bytes32(decision_hash_hex),
            sha256_hex_to_bytes32(explanation_hash_hex),
            sha256_hex_to_bytes32(model_hash_hex),
            eti_scaled,
            anomaly_type,
            conf_scaled,
            auto_processed,
            offchain_uri,
        )
        receipt, latency_ms = self._send_tx(tx_fn, from_address=from_address)
        block = self.w3.eth.get_block(receipt.blockNumber)

        return {
            "decision_id_label": decision_id_str,
            "decision_id": "0x" + decision_id.hex(),
            "decision_hash": decision_hash_hex,
            "explanation_hash": explanation_hash_hex,
            "model_hash": model_hash_hex.lower().removeprefix("0x"),
            "eti_score": round(eti_scaled / SCORE_SCALE, 4),
            "eti_scaled": eti_scaled,
            "anomaly_type": anomaly_type,
            "confidence": round(conf_scaled / SCORE_SCALE, 4),
            "confidence_scaled": conf_scaled,
            "auto_processed": auto_processed,
            "offchain_uri": offchain_uri,
            "tx_hash": "0x" + receipt.transactionHash.hex().removeprefix("0x"),
            "block_number": int(receipt.blockNumber),
            "gas_used": int(receipt.gasUsed),
            "effective_gas_price_wei": int(getattr(receipt, "effectiveGasPrice", 0) or 0),
            "latency_ms": round(latency_ms, 3),
            "timestamp": int(block["timestamp"]),
            "status": "CONFIRMED",
            "duplicate_skipped": False,
        }

    def get_model_update(self, checkpoint_key: bytes) -> Dict[str, Any]:
        rec = self.contract.functions.getModelUpdate(checkpoint_key).call()
        return {
            "modelName": rec[0],
            "runId": rec[1],
            "round": int(rec[2]),
            "weightsHash": bytes32_to_hex(rec[3]),
            "offChainURI": rec[4],
            "timestamp": int(rec[5]),
            "logger": rec[6],
        }

    def get_model_update_by_metadata(self, model_name: str, run_id: str, round_num: int) -> Dict[str, Any]:
        rec = self.contract.functions.getModelUpdateByMetadata(model_name, run_id, int(round_num)).call()
        return {
            "modelName": rec[0],
            "runId": rec[1],
            "round": int(rec[2]),
            "weightsHash": bytes32_to_hex(rec[3]),
            "offChainURI": rec[4],
            "timestamp": int(rec[5]),
            "logger": rec[6],
        }

    def get_decision(self, decision_id: bytes) -> Dict[str, Any]:
        rec = self.contract.functions.getDecision(decision_id).call()
        return {
            "decisionId": "0x" + rec[0].hex(),
            "decisionHash": bytes32_to_hex(rec[1]),
            "explanationHash": bytes32_to_hex(rec[2]),
            "modelHash": bytes32_to_hex(rec[3]),
            "etiScore": int(rec[4]),
            "anomalyType": rec[5],
            "confidence": int(rec[6]),
            "autoProcessed": bool(rec[7]),
            "offChainURI": rec[8],
            "timestamp": int(rec[9]),
            "logger": rec[10],
        }

    def get_counts(self) -> Dict[str, int]:
        return {
            "model_updates": int(self.contract.functions.getModelUpdateCount().call()),
            "decisions": int(self.contract.functions.getDecisionCount().call()),
        }

    def get_model_update_events(self, from_block: int = 0) -> List[Dict[str, Any]]:
        events = self.contract.events.ModelUpdateLogged.get_logs(from_block=from_block)
        out = []
        for ev in events:
            args = ev["args"]
            out.append({
                "checkpoint_key": "0x" + args["checkpointKey"].hex(),
                "model_name": args["modelName"],
                "run_id": args["runId"],
                "round": int(args["round"]),
                "weights_hash": bytes32_to_hex(args["weightsHash"]),
                "offchain_uri": args["offChainURI"],
                "timestamp": int(args["timestamp"]),
                "logger": args["logger"],
                "block_number": int(ev["blockNumber"]),
                "tx_hash": "0x" + ev["transactionHash"].hex().removeprefix("0x"),
            })
        return out

    def get_decision_events(self, from_block: int = 0) -> List[Dict[str, Any]]:
        events = self.contract.events.DecisionLogged.get_logs(from_block=from_block)
        out = []
        for ev in events:
            args = ev["args"]
            out.append({
                "decision_id": "0x" + args["decisionId"].hex(),
                "model_hash": bytes32_to_hex(args["modelHash"]),
                "decision_hash": bytes32_to_hex(args["decisionHash"]),
                "explanation_hash": bytes32_to_hex(args["explanationHash"]),
                "eti_score": int(args["etiScore"]) / SCORE_SCALE,
                "anomaly_type": args["anomalyType"],
                "confidence": int(args["confidence"]) / SCORE_SCALE,
                "auto_processed": bool(args["autoProcessed"]),
                "offchain_uri": args["offChainURI"],
                "timestamp": int(args["timestamp"]),
                "logger": args["logger"],
                "block_number": int(ev["blockNumber"]),
                "tx_hash": "0x" + ev["transactionHash"].hex().removeprefix("0x"),
            })
        return out
