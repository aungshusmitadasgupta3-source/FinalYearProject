"""Compile, deploy, and verify AuditLogger.sol on the local Hardhat blockchain."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any

from web3 import Web3

REPO_ROOT = Path(__file__).resolve().parent.parent
BLOCKCHAIN_DIR = REPO_ROOT / "blockchain"
DEPLOYMENT_FILE = BLOCKCHAIN_DIR / "deployments" / "AuditLogger.deployment.json"
DEFAULT_RPC_URL = "http://127.0.0.1:8545"
DEFAULT_CHAIN_ID = 31337


def check_rpc(rpc_url: str = DEFAULT_RPC_URL, expected_chain_id: int = DEFAULT_CHAIN_ID) -> Web3:
    """Verify RPC connectivity and chain ID."""
    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 5.0}))
    if not w3.is_connected():
        raise ConnectionError(f"Cannot reach Ethereum RPC node at {rpc_url}")
    chain_id = int(w3.eth.chain_id)
    if chain_id != expected_chain_id:
        raise ValueError(f"Expected chain ID {expected_chain_id}, got {chain_id}")
    return w3


def check_deployment_health(
    rpc_url: str = DEFAULT_RPC_URL,
    deployment_file: Path = DEPLOYMENT_FILE,
    expected_chain_id: int = DEFAULT_CHAIN_ID,
) -> Dict[str, Any]:
    """Detect missing or stale deployment metadata after a local node restart."""
    if not deployment_file.is_file():
        return {"healthy": False, "reason": "deployment_file_missing"}
    info = json.loads(deployment_file.read_text(encoding="utf-8"))
    w3 = check_rpc(rpc_url, expected_chain_id)
    addr = Web3.to_checksum_address(info["address"])
    code = w3.eth.get_code(addr)
    if not code or code == b"":
        return {"healthy": False, "reason": "no_bytecode_at_address", "address": addr}
    live_hash = "0x" + Web3.keccak(code).hex().lower().removeprefix("0x")
    saved_hash = "0x" + info.get("bytecodeHash", "").lower().removeprefix("0x")
    if saved_hash != "0x" and live_hash != saved_hash:
        return {"healthy": False, "reason": "bytecode_hash_mismatch", "address": addr}
    return {"healthy": True, "address": addr, "chain_id": int(w3.eth.chain_id), "deployment": info}


def compile_and_deploy(rpc_url: str = DEFAULT_RPC_URL, expected_chain_id: int = DEFAULT_CHAIN_ID) -> Dict[str, Any]:
    """Verify node, compile AuditLogger.sol, deploy via Hardhat, and verify live bytecode."""
    w3 = check_rpc(rpc_url, expected_chain_id)
    print(f"[OK] Connected to {rpc_url} (chainId={w3.eth.chain_id}, block={w3.eth.block_number})")

    npx_cmd = "npx.cmd" if sys.platform == "win32" else "npx"
    print("[INFO] Compiling AuditLogger.sol...")
    subprocess.run([npx_cmd, "hardhat", "compile"], cwd=str(BLOCKCHAIN_DIR), check=True)

    print("[INFO] Deploying AuditLogger.sol to localhost...")
    subprocess.run(
        [npx_cmd, "hardhat", "run", "scripts/deploy.js", "--network", "localhost"],
        cwd=str(BLOCKCHAIN_DIR),
        check=True,
    )

    health = check_deployment_health(rpc_url, DEPLOYMENT_FILE, expected_chain_id)
    if not health["healthy"]:
        raise RuntimeError(f"Post-deployment verification failed: {health}")

    info = health["deployment"]
    print(f"[OK] Verified deployment at {info['address']} (tx={info['txHash']}, gas={info['gasUsed']})")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compile, deploy, and verify AuditLogger.sol")
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL)
    parser.add_argument("--chain-id", type=int, default=DEFAULT_CHAIN_ID)
    parser.add_argument("--check-only", action="store_true", help="Only verify existing deployment health")
    args = parser.parse_args()

    if args.check_only:
        result = check_deployment_health(args.rpc_url, DEPLOYMENT_FILE, args.chain_id)
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["healthy"] else 1)

    compile_and_deploy(args.rpc_url, args.chain_id)
