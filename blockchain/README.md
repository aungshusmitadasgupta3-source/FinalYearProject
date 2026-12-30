# Blockchain-Based Audit Logging & Off-Chain Storage (Step 4 / Phase 6)

This directory implements **Step 4** of the Federated Learning-based Network Intrusion Detection System (NIDS) research methodology: immutable blockchain audit logging and off-chain artifact integrity verification using **Solidity**, **Hardhat**, **Web3.py**, **SHA-256**, and local simulated off-chain storage (with an optional local **IPFS Kubo** adapter).

> **Important Research & Scope Disclosure**
> - The local Hardhat node (`http://127.0.0.1:8545`, Chain ID `31337`) is a single-node **development blockchain**, **not** a production multi-node permissioned Clique Proof-of-Authority (PoA) network. Transaction latencies reflect instant local mining rather than WAN/PoA consensus latency.
> - **Local simulated off-chain storage** is the default tested backend. The **IPFS Kubo adapter** (`ipfs://` URIs) is implemented for future local-daemon use only and is **untested** in this environment because IPFS Kubo is not installed.
> - Auditing of the 30 pre-existing checkpoints (`mlp`: 15 rounds, `cnn_gru`: 5, `cnn_bilstm`: 5, `tabnet`: 5) is **retrospective**: blockchain timestamps record audit submission time, not the original Federated Learning training time.
> - Throughput benchmarks explicitly label load-test records as `synthetic_benchmark_payload` and never mix them with actual AI inference records.

---

## Architecture

```text
Existing FL Pipeline (Steps 1–3)             Blockchain Audit Layer (Step 4)
────────────────────────────────             ───────────────────────────────
saved_models/<arch>/global_model_round_r.pt ─┐
saved_models/<arch>/model_hashes.json       ─┼─▶ SHA-256 byte verification
                                             │        │
server/server.py (optional hook) ────────────┘        ▼
                                             Off-Chain Storage (storage.py)
xai_eti.py (actual per-sample SHAP/LIME/ETI) ─▶  local:// (tested) | ipfs:// (optional)
                                                      │
                                                      ▼
                                             Web3.py Client (blockchain_logger.py)
                                                      │
                                                      ▼
                                             AuditLogger.sol on Hardhat (127.0.0.1:8545)
                                             • Authorized logger access control
                                             • Fixed-point ETI & confidence (×10,000)
                                             • Duplicate checkpoint/decision protection
                                             • Events: ModelUpdateLogged, DecisionLogged
```

### Fixed-Point Score Encoding & ETI Routing

Solidity does not natively support floating-point numbers. Normalized scores in `[0.0, 1.0]` are multiplied by `10,000` (`SCORE_SCALE`):

- `ETI = 0.82` → `8200`
- `Confidence = 0.95` → `9500`
- `Threshold = 0.75` → `7500` (`DEFAULT_ETI_THRESHOLD`)

Decision routing enforced on-chain:
- `etiScore >= 7500` (`ETI >= 0.75`): `autoProcessed = true` (eligible for automatic processing)
- `etiScore < 7500` (`ETI < 0.75`): `autoProcessed = false` (human review required)

Both categories are logged on-chain. No real network blocking or enforcement actions are performed.

### Discrepancy Note: ETI Formula

The original research proposal sketched an ETI formula incorporating user/expert confidence ratings. The actual implemented formula in `xai_eti.py` is:

```text
ETI = (Fidelity + Stability + Cross-method Consistency) / 3
```

where:
- **Fidelity:** `0.5 * (clip(1 - |p_model - p_lime_local|) + clip(lime_r2_score))`
- **Stability:** Top-`k` (`k=15`) feature overlap between original and Gaussian-perturbed Gradient SHAP attributions
- **Cross-method Consistency:** `0.5 * (top-k SHAP–LIME overlap + clip((Spearman_rho + 1) / 2))`

This integration **preserves the teammates' implemented formula verbatim** and exports per-sample components rather than fabricating expert confidence scores.

---

## Smart Contract Functions (`contracts/AuditLogger.sol`)

### Extended Primary Interfaces
- `logModelUpdate(string modelName, string runId, uint256 round, bytes32 weightsHash, string offChainURI)`
- `logDecision(bytes32 decisionId, bytes32 decisionHash, bytes32 explanationHash, bytes32 modelHash, uint256 etiScore, string anomalyType, uint256 confidence, bool autoProcessed, string offChainURI)`

### Backward-Compatible Proposal Overloads
- `logModelUpdate(uint256 round, bytes32 weightsHash, string offChainURI)`
- `logDecision(bytes32 decisionHash, bytes32 explanationHash, uint256 etiScore, string anomalyType, uint256 confidence)`

Supported attack categories: `Normal`, `DoS`, `Probe`, `R2L`, `U2R`.

---

## Directory Layout

```text
blockchain/
├── contracts/AuditLogger.sol
├── scripts/deploy.js
├── tests/
│   ├── contracts/AuditLogger.test.js
│   └── test_blockchain_python.py
├── deployments/                 # Contract address, ABI, tx metadata (generated)
├── hardhat.config.js
├── package.json / package-lock.json
├── requirements.txt
├── deploy.py
├── storage.py
├── blockchain_logger.py
├── model_audit.py
├── decision_audit.py
├── verify_integrity.py
├── benchmark.py
├── prepare_xai_data.py
└── README.md
```

---

## Setup & Usage (Windows PowerShell)

### 1. Install Dependencies

```powershell
# Project-local Hardhat dependencies
cd blockchain
npm install
cd ..

# Isolated Python environment for blockchain modules
python -m venv blockchain\.venv
blockchain\.venv\Scripts\python.exe -m pip install -r blockchain\requirements.txt
```

### 2. Compile & Run Solidity Contract Tests

```powershell
cd blockchain
npx hardhat compile
npx hardhat test
cd ..
```

### 3. Start Local Hardhat Node (keep running in Terminal 1)

```powershell
cd blockchain
npx hardhat node --hostname 127.0.0.1 --port 8545
```

### 4. Deploy & Verify Smart Contract (Terminal 2)

```powershell
blockchain\.venv\Scripts\python.exe blockchain\deploy.py
```

Check for stale deployment metadata after restarting the node:

```powershell
blockchain\.venv\Scripts\python.exe blockchain\deploy.py --check-only
```

### 5. Audit All 30 Existing Model Checkpoints (Retrospective)

```powershell
blockchain\.venv\Scripts\python.exe blockchain\model_audit.py --run-id retrospective_audit_v1
```

### 6. Integrity Verification & Tampering Detection

```powershell
blockchain\.venv\Scripts\python.exe blockchain\verify_integrity.py
```

Original checkpoints are never modified; tampering tests run on temporary copies.

### 7. Optional Future Federated Learning Integration

Blockchain logging is **disabled by default** so existing commands behave identically:

```powershell
# Default (blockchain disabled)
python main.py --model mlp --rounds 5

# Optional blockchain audit logging enabled
python main.py --model mlp --rounds 5 --enable-blockchain --blockchain-run-id fl_live_v1
```

If blockchain logging fails during training, a warning is printed and the pending audit record is persisted under `blockchain/pending_audits/` for safe retry.

### 8. Optional XAI/ETI Per-Sample Export & Decision Logging

```powershell
# 1. Regenerate gitignored train_processed.csv using existing preprocessor.joblib (no refit)
blockchain\.venv\Scripts\python.exe blockchain\prepare_xai_data.py

# 2. Export actual SHAP, LIME, and per-sample ETI records
python xai_eti.py

# 3. Log actual per-sample decisions & explanations on-chain
blockchain\.venv\Scripts\python.exe blockchain\decision_audit.py
```

### 9. Run Python Tests & Benchmarks

```powershell
blockchain\.venv\Scripts\python.exe -m pytest blockchain\tests\test_blockchain_python.py -v
blockchain\.venv\Scripts\python.exe blockchain\benchmark.py --batch-sizes 10 25 50 100
```

Outputs are written to `results/blockchain/`:
- `model_audit_logs.csv`
- `decision_audit_logs.csv` (when actual XAI records are generated)
- `blockchain_transaction_metrics.csv`
- `blockchain_summary.json`
- `throughput_results.csv`
- `integrity_verification_results.csv`
- `blockchain_latency.png`
- `blockchain_gas_usage.png`
- `blockchain_throughput.png`
- `eti_threshold_sensitivity.csv` & `eti_threshold_sensitivity.png`
- `eti_effectiveness_stats.csv` & `eti_distributions.png`
- `eti_evaluation_summary.json`
- `e2e_latency_samples.csv`, `e2e_latency_summary.json` & `e2e_latency_breakdown.png`

---

## Additional Research Evaluation Findings (MLP Round 15, n = 50 Actual Samples)

Run the standalone evaluation scripts with:

```powershell
# ETI threshold sensitivity & effectiveness (offline, reads existing JSONL)
blockchain\.venv\Scripts\python.exe blockchain\evaluate_eti.py

# Direct per-sample end-to-end latency probe (requires running Hardhat node)
blockchain\.venv\Scripts\python.exe blockchain\measure_e2e_latency.py --num-samples 10
```

### Key Findings & Methodological Limitations
- **Threshold Sensitivity (`0.50`–`0.90`):** Baseline overall accuracy on the 50 stratified samples is `66.0%` (33 correct, 17 incorrect). At `0.75`, only `1/50` (`2.0%`) is auto-accepted (`0.0%` accurate — a single False Positive with high explanation stability/consistency). At `0.70`, `4/50` (`8.0%`) are auto-accepted (`75.0%` accurate; `16/17` errors caught; `30/33` correct predictions over-routed). At `0.50`, `48/50` (`96.0%`) are auto-accepted (`64.6%` accurate; `0/17` errors caught).
- **ETI Effectiveness:** Correct predictions averaged `ETI = 0.6130` (`n=33`), while incorrect predictions averaged `0.6397` (`n=17`; Mann-Whitney `U=227.0`, `p=0.2777`; point-biserial `r=-0.1887`, `p=0.1894`). Binary attack TP (`n=32`, mean `0.6096`) vs FP (`n=3`, mean `0.6999`) yielded `p=0.4455`. **Interpretation:** Because ETI measures explanation quality (fidelity, stability, SHAP–LIME agreement) rather than predictive accuracy, a model can be stably and consistently wrong. In this `n=50` sample, ETI alone is not a statistically significant discriminator of prediction correctness and should be combined with calibrated confidence or uncertainty estimation rather than used solo for automated blocking.
- **Direct End-to-End Per-Sample Latency (`n=10`, single-sample mode):** Mean directly measured E2E latency is **`377.45 ms`** (median `330.14 ms`, min `290.03 ms`, max `553.48 ms`, p95 `517.21 ms`), versus sum of component means **`377.39 ms`** (overhead difference `0.06 ms`). Gradient SHAP (original + noisy stability pass) accounts for **`81.3%`** (`306.79 ms`), local Hardhat confirmation **`8.9%`** (`33.44 ms`), and LIME **`8.8%`** (`33.35 ms`). Because Hardhat instant-mines locally, multi-node PoA/WAN latency would be substantially higher.

---

## Troubleshooting

- **Stale deployment detected:** Restarting `hardhat node` wipes local chain state. Re-run `blockchain\deploy.py`.
- **Port 8545 already in use:** Stop the existing Hardhat node or specify `--rpc-url`.
- **SHA-256 mismatch error:** Do not modify saved checkpoints; verify against `saved_models/<arch>/model_hashes.json`.
- **IPFS mode unavailable:** Local IPFS Kubo is not installed; keep default `--storage-mode local`.
- **Non-local IPFS refused:** `IPFSStorageAdapter` intentionally blocks non-localhost endpoints so project data is never sent to public gateways.
