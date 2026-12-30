"""Comprehensive blockchain performance benchmarking and chart generation.

Measures actual on-chain performance against the local Hardhat development node:
- Smart contract deployment gas
- Model update logging gas & latency (from audited checkpoints + optional benchmark run)
- AI decision logging gas & latency
- Transaction confirmation latency stats (mean, median, min, max, p95 in ms)
- Sequential & concurrent throughput (TPS) for batch sizes 10, 25, 50, 100
- Access control rejection, duplicate rejection, and tampering detection results

Synthetic benchmark payloads are EXPLICITLY labeled as `synthetic_benchmark_payload`
and are never mixed into actual model prediction records.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from web3 import Web3

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blockchain.blockchain_logger import (
    BlockchainAuditLogger,
    DEFAULT_DEPLOYMENT_FILE,
    DEFAULT_RPC_URL,
    derive_decision_id,
    sha256_hex_to_bytes32,
)
from blockchain.storage import compute_json_sha256

RESULTS_DIR = REPO_ROOT / "results" / "blockchain"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def compute_latency_stats(values_ms: List[float]) -> Dict[str, float]:
    if not values_ms:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "p95_ms": 0.0}
    arr = np.array(values_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _send_synthetic_decision(
    w3: Web3,
    contract,
    sender: str,
    nonce: int,
    label: str,
    model_hash_bytes: bytes,
    eti_scaled: int,
    anomaly_type: str,
    conf_scaled: int,
) -> Dict[str, Any]:
    dec_payload = {
        "data_source": "synthetic_benchmark_payload",
        "label": label,
        "anomaly_type": anomaly_type,
        "eti_scaled": eti_scaled,
        "conf_scaled": conf_scaled,
    }
    exp_payload = {
        "data_source": "synthetic_benchmark_payload",
        "label": label,
        "note": "Synthetic payload strictly for blockchain throughput/gas load testing",
    }
    dh_hex, _ = compute_json_sha256(dec_payload)
    eh_hex, _ = compute_json_sha256(exp_payload)
    did = derive_decision_id(label)
    auto_processed = eti_scaled >= 7500

    tx_fn = contract.functions.logDecision(
        did,
        sha256_hex_to_bytes32(dh_hex),
        sha256_hex_to_bytes32(eh_hex),
        model_hash_bytes,
        eti_scaled,
        anomaly_type,
        conf_scaled,
        auto_processed,
        f"local://synthetic_benchmark/{label}.json",
    )
    t0 = time.perf_counter()
    tx_hash = tx_fn.transact({"from": sender, "nonce": nonce})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=60)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": receipt.status == 1,
        "tx_hash": "0x" + receipt.transactionHash.hex().removeprefix("0x"),
        "block_number": int(receipt.blockNumber),
        "gas_used": int(receipt.gasUsed),
        "latency_ms": round(latency_ms, 3),
        "label": label,
    }


def _run_batch(
    logger: BlockchainAuditLogger,
    batch_size: int,
    mode: str,
    run_tag: str,
    model_hash_bytes: bytes,
) -> Dict[str, Any]:
    categories = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    # Use distinct local Hardhat accounts for concurrent submission to avoid nonce collisions
    accounts = [Web3.to_checksum_address(a) for a in logger.w3.eth.accounts[:10]]
    owner = accounts[0]

    # Ensure sender accounts are authorized for concurrent benchmark
    if mode == "concurrent":
        for acc in accounts[1:5]:
            if not logger.contract.functions.authorizedLoggers(acc).call():
                tx = logger.contract.functions.setAuthorizedLogger(acc, True).transact({"from": owner})
                logger.w3.eth.wait_for_transaction_receipt(tx)
        active_accounts = accounts[:5]
    else:
        active_accounts = [owner]

    base_nonces = {acc: logger.w3.eth.get_transaction_count(acc, "pending") for acc in active_accounts}
    per_acc_offset = {acc: 0 for acc in active_accounts}

    jobs = []
    for i in range(batch_size):
        acc = active_accounts[i % len(active_accounts)]
        nonce = base_nonces[acc] + per_acc_offset[acc]
        per_acc_offset[acc] += 1
        cat = categories[i % len(categories)]
        eti = 8200 if i % 3 != 0 else 6400
        conf = 9000 + (i % 900)
        label = f"bench_{run_tag}_{mode}_b{batch_size}_{i}"
        jobs.append((acc, nonce, label, eti, cat, conf))

    tx_rows: List[Dict[str, Any]] = []
    failures = 0
    t_start = time.perf_counter()

    if mode == "sequential":
        for acc, nonce, label, eti, cat, conf in jobs:
            try:
                res = _send_synthetic_decision(
                    logger.w3, logger.contract, acc, nonce, label, model_hash_bytes, eti, cat, conf
                )
                tx_rows.append(res)
                if not res["ok"]:
                    failures += 1
            except Exception as exc:
                failures += 1
                tx_rows.append({"ok": False, "error": str(exc), "latency_ms": 0.0, "gas_used": 0, "label": label})
    else:
        # Each worker uses a separate Web3 HTTPProvider for clean thread safety
        def worker(job):
            acc, nonce, label, eti, cat, conf = job
            local_w3 = Web3(Web3.HTTPProvider(logger.rpc_url, request_kwargs={"timeout": 30.0}))
            local_contract = local_w3.eth.contract(address=logger.contract_address, abi=logger.abi)
            return _send_synthetic_decision(
                local_w3, local_contract, acc, nonce, label, model_hash_bytes, eti, cat, conf
            )

        with ThreadPoolExecutor(max_workers=len(active_accounts)) as pool:
            futs = [pool.submit(worker, j) for j in jobs]
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    tx_rows.append(res)
                    if not res["ok"]:
                        failures += 1
                except Exception as exc:
                    failures += 1
                    tx_rows.append({"ok": False, "error": str(exc), "latency_ms": 0.0, "gas_used": 0})

    elapsed_sec = time.perf_counter() - t_start
    confirmed = sum(1 for r in tx_rows if r.get("ok"))
    latencies = [r["latency_ms"] for r in tx_rows if r.get("ok")]
    gases = [r["gas_used"] for r in tx_rows if r.get("ok")]
    tps = confirmed / elapsed_sec if elapsed_sec > 0 else 0.0
    lat_stats = compute_latency_stats(latencies)

    summary = {
        "data_source": "synthetic_benchmark_payload",
        "mode": mode,
        "batch_size": batch_size,
        "confirmed_txs": confirmed,
        "failed_txs": failures,
        "success_rate_pct": round((confirmed / batch_size) * 100.0, 2) if batch_size else 0.0,
        "total_elapsed_sec": round(elapsed_sec, 4),
        "tps": round(tps, 2),
        "avg_gas_used": round(float(np.mean(gases)), 1) if gases else 0.0,
        "latency_mean_ms": lat_stats["mean_ms"],
        "latency_median_ms": lat_stats["median_ms"],
        "latency_min_ms": lat_stats["min_ms"],
        "latency_max_ms": lat_stats["max_ms"],
        "latency_p95_ms": lat_stats["p95_ms"],
    }
    return {"summary": summary, "tx_rows": tx_rows}


def test_negative_security_checks(logger: BlockchainAuditLogger, model_hash_bytes: bytes) -> Dict[str, Any]:
    """Verify unauthorized access rejection and duplicate record protection on live node."""
    unauth = Web3.to_checksum_address(logger.w3.eth.accounts[9])
    results = {
        "unauthorized_model_update_rejected": False,
        "unauthorized_decision_rejected": False,
        "duplicate_model_update_rejected": False,
        "duplicate_decision_rejected": False,
        "invalid_eti_rejected": False,
        "invalid_confidence_rejected": False,
    }

    # Unauthorized model update
    try:
        logger.contract.functions.logModelUpdate(
            "mlp", "unauth_test", 1, model_hash_bytes, "local://unauth"
        ).call({"from": unauth})
    except Exception:
        results["unauthorized_model_update_rejected"] = True

    # Unauthorized decision
    try:
        logger.contract.functions.logDecision(
            derive_decision_id("unauth_dec"), model_hash_bytes, model_hash_bytes, model_hash_bytes,
            8000, "DoS", 9000, True, "local://unauth"
        ).call({"from": unauth})
    except Exception:
        results["unauthorized_decision_rejected"] = True

    # Duplicate model update (if retrospective_audit_v1 mlp r1 exists)
    if logger.model_update_exists("mlp", "retrospective_audit_v1", 1):
        try:
            logger.contract.functions.logModelUpdate(
                "mlp", "retrospective_audit_v1", 1, model_hash_bytes, "local://dup"
            ).call({"from": logger.account})
        except Exception:
            results["duplicate_model_update_rejected"] = True

    # Duplicate decision (check any existing decision id)
    existing_events = logger.get_decision_events()
    if existing_events:
        ev = existing_events[0]
        try:
            logger.contract.functions.logDecision(
                bytes.fromhex(ev["decision_id"].removeprefix("0x")),
                model_hash_bytes, model_hash_bytes, model_hash_bytes,
                8000, "DoS", 9000, True, "local://dup"
            ).call({"from": logger.account})
        except Exception:
            results["duplicate_decision_rejected"] = True

    # Invalid ETI (> 10000)
    try:
        logger.contract.functions.logDecision(
            derive_decision_id("bad_eti"), model_hash_bytes, model_hash_bytes, model_hash_bytes,
            10001, "DoS", 9000, True, "local://bad"
        ).call({"from": logger.account})
    except Exception:
        results["invalid_eti_rejected"] = True

    # Invalid confidence (> 10000)
    try:
        logger.contract.functions.logDecision(
            derive_decision_id("bad_conf"), model_hash_bytes, model_hash_bytes, model_hash_bytes,
            8000, "DoS", 10001, True, "local://bad"
        ).call({"from": logger.account})
    except Exception:
        results["invalid_confidence_rejected"] = True

    return results


def generate_charts(
    tx_metrics_rows: List[Dict[str, Any]],
    throughput_rows: List[Dict[str, Any]],
    deploy_gas: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Latency chart
    model_lats = [r["latency_ms"] for r in tx_metrics_rows if r["operation"] == "logModelUpdate" and r["status"] == "CONFIRMED"]
    dec_lats = [r["latency_ms"] for r in tx_metrics_rows if r["operation"] == "logDecision_synthetic" and r["status"] == "CONFIRMED"]
    actual_dec_lats = [r["latency_ms"] for r in tx_metrics_rows if r["operation"] == "logDecision_actual" and r["status"] == "CONFIRMED"]

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    labels, data = [], []
    if model_lats:
        labels.append("Model Update\n(Actual Audit)")
        data.append(model_lats)
    if actual_dec_lats:
        labels.append("AI Decision\n(Actual XAI/ETI)")
        data.append(actual_dec_lats)
    if dec_lats:
        labels.append("AI Decision\n(Synthetic Bench)")
        data.append(dec_lats)

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "#c0392b", "markeredgecolor": "#111"})
    colors = ["#2e86c1", "#17a589", "#7d3c98"]
    for patch, color in zip(bp["boxes"], colors[: len(bp["boxes"])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    all_max = max(max(vals) for vals in data)
    ax.set_ylim(0, all_max * 1.22)
    for i, vals in enumerate(data, start=1):
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95))
        ax.text(i, max(vals) + all_max * 0.03, f"med={med:.1f} ms\np95={p95:.1f} ms",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1c2833")

    ax.set_ylabel("Transaction Confirmation Latency (ms)")
    ax.set_title("Local Hardhat Transaction Confirmation Latency Breakdown", pad=16)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_dir / "blockchain_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Gas usage chart
    model_gas = [r["gas_used"] for r in tx_metrics_rows if r["operation"] == "logModelUpdate" and r["status"] == "CONFIRMED"]
    dec_gas_actual = [r["gas_used"] for r in tx_metrics_rows if r["operation"] == "logDecision_actual" and r["status"] == "CONFIRMED"]
    dec_gas_syn = [r["gas_used"] for r in tx_metrics_rows if r["operation"] == "logDecision_synthetic" and r["status"] == "CONFIRMED"]

    gas_labels = ["Contract\nDeployment", "logModelUpdate\n(Mean Gas)"]
    gas_vals = [deploy_gas, float(np.mean(model_gas)) if model_gas else 0.0]
    gas_colors = ["#1b4f72", "#2e86c1"]
    if dec_gas_actual:
        gas_labels.append("logDecision\n(Actual XAI Mean)")
        gas_vals.append(float(np.mean(dec_gas_actual)))
        gas_colors.append("#17a589")
    if dec_gas_syn:
        gas_labels.append("logDecision\n(Synthetic Mean)")
        gas_vals.append(float(np.mean(dec_gas_syn)))
        gas_colors.append("#7d3c98")

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=300)
    bars = ax.bar(gas_labels, gas_vals, color=gas_colors, edgecolor="#1c2833", width=0.55)
    max_g = max(gas_vals) if gas_vals else 1.0
    ax.set_ylim(0, max_g * 1.18)
    for bar, val in zip(bars, gas_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max_g * 0.02,
                f"{int(round(val)):,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Gas Used (Units)")
    ax.set_title("AuditLogger.sol Actual Gas Consumption (Confirmed Receipts)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_dir / "blockchain_gas_usage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Throughput chart
    seq_rows = sorted([r for r in throughput_rows if r["mode"] == "sequential"], key=lambda x: x["batch_size"])
    con_rows = sorted([r for r in throughput_rows if r["mode"] == "concurrent"], key=lambda x: x["batch_size"])

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=300)
    ax.set_ylim(25, max(r["tps"] for r in throughput_rows) + 4)
    if seq_rows:
        ax.plot([r["batch_size"] for r in seq_rows], [r["tps"] for r in seq_rows],
                marker="o", linewidth=2.2, color="#2e86c1", label="Sequential (1 account)")
        for r in seq_rows:
            dy = -14 if r["batch_size"] == 50 else 8
            ax.annotate(f"{r['tps']:.1f}", (r["batch_size"], r["tps"]),
                        textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.5, color="#1b4f72")
    if con_rows:
        ax.plot([r["batch_size"] for r in con_rows], [r["tps"] for r in con_rows],
                marker="s", linewidth=2.2, color="#17a589", label="Concurrent (5 accounts)")
        for r in con_rows:
            dy = 8 if r["batch_size"] == 50 else -14
            ax.annotate(f"{r['tps']:.1f}", (r["batch_size"], r["tps"]),
                        textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.5, color="#0e6251")

    ax.set_xlabel("Batch Size (Number of Confirmed Transactions)")
    ax.set_ylabel("Throughput (TPS)")
    ax.set_title("Local Hardhat Throughput — Sequential vs. Concurrent (Synthetic Payloads)", pad=14)
    ax.set_xticks(sorted({r["batch_size"] for r in throughput_rows}))
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "blockchain_throughput.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    rpc_url: str = DEFAULT_RPC_URL,
    batch_sizes: List[int] | None = None,
    output_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    batch_sizes = batch_sizes or [10, 25, 50, 100]
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = BlockchainAuditLogger(rpc_url=rpc_url)
    deployment = json.loads(DEFAULT_DEPLOYMENT_FILE.read_text(encoding="utf-8"))
    deploy_gas = int(deployment["gasUsed"])
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Collect existing model audit tx metrics if present
    tx_metrics_rows: List[Dict[str, Any]] = []
    model_csv = output_dir / "model_audit_logs.csv"
    if model_csv.is_file():
        with model_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "CONFIRMED":
                    tx_metrics_rows.append({
                        "operation": "logModelUpdate",
                        "data_source": "actual_model_checkpoint_retrospective_audit",
                        "identifier": f"{r['model_name']}_r{r['round']}",
                        "tx_hash": r["tx_hash"],
                        "block_number": int(r["block_number"]),
                        "gas_used": int(r["gas_used"]),
                        "latency_ms": float(r["latency_ms"]),
                        "status": r["status"],
                    })

    # Collect actual XAI decision audit tx metrics if present
    decision_csv = output_dir / "decision_audit_logs.csv"
    if decision_csv.is_file():
        with decision_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "CONFIRMED":
                    tx_metrics_rows.append({
                        "operation": "logDecision_actual",
                        "data_source": r.get("data_source", "actual_xai_inference"),
                        "identifier": r["decision_id_label"],
                        "tx_hash": r["tx_hash"],
                        "block_number": int(r["block_number"]),
                        "gas_used": int(r["gas_used"]),
                        "latency_ms": float(r["latency_ms"]),
                        "status": r["status"],
                    })

    # Use real audited MLP round 15 hash if present, else deterministic bench hash
    if logger.model_update_exists("mlp", "retrospective_audit_v1", 15):
        rec = logger.get_model_update_by_metadata("mlp", "retrospective_audit_v1", 15)
        model_hash_bytes = sha256_hex_to_bytes32(rec["weightsHash"])
    else:
        model_hash_bytes = derive_decision_id("synthetic_benchmark_model_ref")

    print(f"\n=== Running Blockchain Throughput & Gas Benchmark (run_tag={run_tag}) ===")
    print(f"Batch sizes: {batch_sizes} | Note: Throughput uses synthetic_benchmark_payloads")
    throughput_rows: List[Dict[str, Any]] = []
    for mode in ("sequential", "concurrent"):
        for bsize in batch_sizes:
            res = _run_batch(logger, bsize, mode, run_tag, model_hash_bytes)
            s = res["summary"]
            throughput_rows.append(s)
            print(
                f"  [{mode:10s}] batch={bsize:3d} | confirmed={s['confirmed_txs']:3d} | "
                f"TPS={s['tps']:6.2f} | mean_lat={s['latency_mean_ms']:6.2f} ms | "
                f"p95={s['latency_p95_ms']:6.2f} ms | gas={s['avg_gas_used']:,.0f}"
            )
            for row in res["tx_rows"]:
                if row.get("ok"):
                    tx_metrics_rows.append({
                        "operation": "logDecision_synthetic",
                        "data_source": "synthetic_benchmark_payload",
                        "identifier": row["label"],
                        "tx_hash": row["tx_hash"],
                        "block_number": row["block_number"],
                        "gas_used": row["gas_used"],
                        "latency_ms": row["latency_ms"],
                        "status": "CONFIRMED",
                    })

    # Security / negative checks
    sec_checks = test_negative_security_checks(logger, model_hash_bytes)

    # Save transaction metrics CSV
    tx_csv = output_dir / "blockchain_transaction_metrics.csv"
    tx_fields = ["operation", "data_source", "identifier", "tx_hash", "block_number", "gas_used", "latency_ms", "status"]
    with tx_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=tx_fields)
        writer.writeheader()
        writer.writerows(tx_metrics_rows)

    # Save throughput CSV
    tp_csv = output_dir / "throughput_results.csv"
    tp_fields = [
        "data_source", "mode", "batch_size", "confirmed_txs", "failed_txs",
        "success_rate_pct", "total_elapsed_sec", "tps", "avg_gas_used",
        "latency_mean_ms", "latency_median_ms", "latency_min_ms",
        "latency_max_ms", "latency_p95_ms",
    ]
    with tp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=tp_fields)
        writer.writeheader()
        writer.writerows(throughput_rows)

    # Build summary JSON
    model_rows = [r for r in tx_metrics_rows if r["operation"] == "logModelUpdate"]
    actual_dec_rows = [r for r in tx_metrics_rows if r["operation"] == "logDecision_actual"]
    syn_dec_rows = [r for r in tx_metrics_rows if r["operation"] == "logDecision_synthetic"]
    counts = logger.get_counts()

    # Load integrity verification results if available
    integrity_summary = []
    int_csv = output_dir / "integrity_verification_results.csv"
    if int_csv.is_file():
        with int_csv.open(encoding="utf-8") as f:
            integrity_summary = list(csv.DictReader(f))

    # Load end-to-end XAI timing breakdown if available
    e2e_timing = None
    e2e_path = REPO_ROOT / "results" / "xai_timing_breakdown.json"
    if e2e_path.is_file():
        e2e_timing = json.loads(e2e_path.read_text(encoding="utf-8"))

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "network_environment": {
            "type": "Local Hardhat development blockchain (NOT a multi-node Clique PoA network)",
            "rpc_url": logger.rpc_url,
            "chain_id": logger.expected_chain_id,
            "contract_address": logger.contract_address,
            "deploy_tx_hash": deployment["txHash"],
            "deploy_gas_used": deploy_gas,
            "deploy_latency_ms": deployment.get("deployLatencyMs"),
            "storage_mode_tested": "local_simulated",
            "ipfs_kubo_status": "adapter_implemented_untested_no_local_daemon",
        },
        "onchain_totals": counts,
        "gas_consumption": {
            "deployment_gas": deploy_gas,
            "model_update_mean_gas": round(float(np.mean([r["gas_used"] for r in model_rows])), 1) if model_rows else None,
            "model_update_min_gas": int(min(r["gas_used"] for r in model_rows)) if model_rows else None,
            "model_update_max_gas": int(max(r["gas_used"] for r in model_rows)) if model_rows else None,
            "actual_decision_mean_gas": round(float(np.mean([r["gas_used"] for r in actual_dec_rows])), 1) if actual_dec_rows else None,
            "synthetic_decision_mean_gas": round(float(np.mean([r["gas_used"] for r in syn_dec_rows])), 1) if syn_dec_rows else None,
        },
        "latency_ms": {
            "model_update_actual_audit": compute_latency_stats([r["latency_ms"] for r in model_rows]),
            "decision_actual_xai": compute_latency_stats([r["latency_ms"] for r in actual_dec_rows]),
            "decision_synthetic_benchmark": compute_latency_stats([r["latency_ms"] for r in syn_dec_rows]),
        },
        "throughput_summary": throughput_rows,
        "security_and_validation_checks": sec_checks,
        "integrity_verification_checks": integrity_summary,
        "end_to_end_xai_timing_breakdown": e2e_timing,
        "notes": [
            "Model checkpoint audits are retrospective; blockchain timestamps record audit submission time, not original FL training time.",
            "Throughput benchmarks use clearly labeled synthetic_benchmark_payload records to avoid mixing load tests with actual AI predictions.",
            "Local Hardhat instant-mining latencies do not represent multi-node PoA/WAN consensus latency.",
        ],
    }

    summary_path = output_dir / "blockchain_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    generate_charts(tx_metrics_rows, throughput_rows, deploy_gas, output_dir)
    print(f"\n[OK] Saved benchmark outputs & 300-DPI charts to {output_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark AuditLogger performance and generate charts")
    parser.add_argument("--rpc-url", default=DEFAULT_RPC_URL)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[10, 25, 50, 100])
    args = parser.parse_args()
    run_benchmark(rpc_url=args.rpc_url, batch_sizes=args.batch_sizes)
