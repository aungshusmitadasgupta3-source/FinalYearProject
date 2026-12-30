# Step 4 (Phase 6) Blockchain Implementation & Research Evaluation Report

**Branch:** `feature/blockchain-audit`  
**Base Commit:** `becc31f`  
**Contract:** `blockchain/contracts/AuditLogger.sol` (Solidity `0.8.24`, optimizer `200`, `viaIR: true`)  
**Network:** Local Hardhat development chain (`http://127.0.0.1:8545`, Chain ID `31337`)  
**Deployed Address:** `0x5FbDB2315678afecb367f032d93F642f64180aa3`  
**Deploy Tx Hash:** `0x771e8cb5c81a712a4d01cf06f7f3ef1e92821f2c19c8f97be89318a78fc2110b`

---

## 1. Executive Summary

Step 4 integrates immutable blockchain audit logging and off-chain artifact verification into the existing Federated Learning-based NIDS pipeline without retraining models, altering datasets/partitions, modifying neural architectures, changing FedAvg math, or overwriting teammates' results.

- **30 / 30** existing model checkpoints (`mlp`: 15 rounds, `cnn_gru`: 5, `cnn_bilstm`: 5, `tabnet`: 5) verified byte-for-byte via SHA-256 and retrospectively audited on-chain.
- **50 / 50** actual MLP (Round 15) XAI/ETI per-sample inference records exported and logged on-chain (`1` auto-processed, `49` human-review-required at threshold `0.75`).
- **4 / 4** integrity verification checks succeeded (`PASS` on originals, `TAMPER_DETECTED` on modified copies of both a model checkpoint and an actual explanation artifact).
- **11 / 11** Solidity unit tests passed; **15 / 15** Python integration tests passed against a live Hardhat node.
- **Type-checking & environment hygiene:** Local `.vscode/settings.json` and `pyrefly.toml` (gitignored) point to `blockchain/.venv/Scripts/python.exe`; all Pyrefly diagnostics in `server/server.py` resolved cleanly using strict runtime type narrowing (`_to_scalar_float(value: object) -> float`).
- **Repository hygiene:** Zero teammates' files modified, zero secrets or credentials detected, zero forbidden paths (`node_modules/`, `.venv/`, `artifacts/`, `cache/`, `.env`) tracked.

---

## 2. Smart Contract & Integration Architecture

- **Extended Primary Interfaces (`AuditLogger.sol`):**
  - `logModelUpdate(string modelName, string runId, uint256 round, bytes32 weightsHash, string offChainURI)`
  - `logDecision(bytes32 decisionId, bytes32 decisionHash, bytes32 explanationHash, bytes32 modelHash, uint256 etiScore, string anomalyType, uint256 confidence, bool autoProcessed, string offChainURI)`
- **Backward-Compatible Proposal Overloads:**
  - `logModelUpdate(uint256 round, bytes32 weightsHash, string offChainURI)`
  - `logDecision(bytes32 decisionHash, bytes32 explanationHash, uint256 etiScore, string anomalyType, uint256 confidence)`
- **Key Guarantees:** Authorized logger access control (`onlyAuthorizedLogger`), fixed-point scaling by `10,000` (`0.75 -> 7500`), on-chain range & category validation (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`), routing consistency enforcement, duplicate checkpoint & decision guards, custom errors for gas efficiency, and indexed audit events (`ModelUpdateLogged`, `DecisionLogged`).
- **Optional FL Integration Hook (`server/server.py`, `main.py`):** Disabled by default (`--enable-blockchain` / `ENABLE_BLOCKCHAIN_AUDIT`). Failures print a warning and persist pending records under `blockchain/pending_audits/` for safe retry.
- **Storage Modes (`blockchain/storage.py`):**
  - `local_simulated` (**implemented & tested default**): references existing checkpoints in place and stores canonical JSON decisions/explanations under `blockchain/offchain_storage/`.
  - `ipfs_kubo_local` (**adapter implemented, untested**): localhost-only HTTP RPC adapter keeping IPFS CIDs strictly separate from SHA-256 digests. Blocks non-local/public gateways.

---

## 3. Automated Test Results

| Suite | Command | Result | Notes |
| :--- | :--- | :--- | :--- |
| Solidity (`Hardhat`) | `npx hardhat test` | **11 / 11 passing** (2 s) | Access control, overloads, multi-arch, multi-run, duplicates, invalid scores/categories/routing |
| Python (`pytest` live) | `pytest blockchain/tests/test_blockchain_python.py -v` | **15 / 15 passing** | Storage, hashing, stale deployment, RPC error, mismatch rejection, tamper detection, multi-arch, duplicates, events, FL hook |
| `_to_scalar_float` unit checks | AST verification script | **17 / 17 passing** | Valid `float`, `int`, `np.float16`/`32`/`64`, `np.int64`, 0-d/1-elem arrays; rejects multi-elem/2D/empty/bool/str/`None` |
| `server.server` regression check | Read-only MLP Round 15 eval | **Exact match** | `loss=1.3577`, `acc=0.7803`, `prec=0.7819`, `rec=0.7803`, `f1_w=0.751`, `f1_m=0.5298` |

---

## 4. Blockchain Performance Results

### 4.1 Gas Consumption (Confirmed Receipts)

| Operation | Count | Mean Gas | Min Gas | Max Gas |
| :--- | :---: | :---: | :---: | :---: |
| Contract deployment | 1 | **2,167,392** | — | — |
| `logModelUpdate` (actual retrospective audit) | 30 | **285,767.4** | 285,129 | 302,409 |
| `logDecision` (actual XAI/ETI inferences) | 50 | **379,202.9** | — | — |
| `logDecision` (synthetic benchmark payloads) | 370 | **391,869.3** | — | — |

### 4.2 Confirmation Latency (ms)

| Workload | n | Mean | Median | Min | Max | p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Actual model checkpoint audit | 30 | 24.821 | 23.095 | 18.457 | 39.365 | 35.606 |
| Actual XAI/ETI decisions | 50 | 20.669 | 19.771 | 17.995 | 29.389 | 26.972 |
| Synthetic throughput benchmark (all modes) | 370 | 75.191 | 64.799 | 19.860 | 231.580 | 150.659 |

### 4.3 Throughput (Synthetic Benchmark Payloads, 100% Success Rate, 0 Failures)

| Mode | Batch Size | Confirmed | Elapsed (s) | TPS | Mean Latency (ms) | p95 (ms) | Avg Gas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sequential (1 account) | 10 | 10 | 0.2708 | **36.93** | 26.70 | 36.74 | 390,776.8 |
| Sequential (1 account) | 25 | 25 | 0.6323 | **39.54** | 24.90 | 29.66 | 391,582.2 |
| Sequential (1 account) | 50 | 50 | 1.7328 | **28.85** | 34.15 | 56.27 | 391,979.9 |
| Sequential (1 account) | 100 | 100 | 2.3814 | **41.99** | 23.42 | 29.88 | 391,994.2 |
| Concurrent (5 accounts) | 10 | 10 | 0.2762 | **36.20** | 115.73 | 143.30 | 390,779.2 |
| Concurrent (5 accounts) | 25 | 25 | 0.8376 | **29.85** | 141.50 | 218.93 | 391,579.3 |
| Concurrent (5 accounts) | 50 | 50 | 1.4920 | **33.51** | 127.80 | 173.09 | 391,982.3 |
| Concurrent (5 accounts) | 100 | 100 | 2.6305 | **38.02** | 117.97 | 141.69 | 391,995.0 |

### 4.4 Security, Validation & Integrity Verification

All 6 live negative security checks passed (`true` in `results/blockchain/blockchain_summary.json`): unauthorized model update rejected, unauthorized decision rejected, duplicate model update rejected, duplicate decision rejected, invalid ETI (`>10000`) rejected, invalid confidence (`>10000`) rejected.

| Verification Case | Identifier | Result |
| :--- | :--- | :---: |
| Original model checkpoint | `mlp:retrospective_audit_v1:r15` | **`PASS`** |
| Tampered copy of model checkpoint | `mlp:retrospective_audit_v1:r15` | **`TAMPER_DETECTED`** |
| Original actual explanation artifact | `mlp_r15_sample_1930.json` | **`PASS`** |
| Tampered copy of explanation artifact | `mlp_r15_sample_1930.json` | **`TAMPER_DETECTED`** |

---

## 5. Additional Research Evaluation Results

### 5.1 ETI Formula & Aggregate XAI Summary (MLP Round 15, `n = 50`)

Preserved teammates' implemented formula verbatim:
`ETI = (Fidelity + Stability + Cross-method Consistency) / 3`

- **Fidelity:** `0.5518` | **Stability:** `0.8853` | **Cross-method Consistency:** `0.4290` (`top-k overlap: 0.4573`, `rank alignment: 0.4007`) | **Mean ETI:** **`0.6220`**
- **Baseline accuracy on the 50 stratified samples:** **`66.0%`** (33 correct, 17 incorrect).
- *Proposal discrepancy note:* The original proposal mentioned user/expert confidence ratings; the implemented codebase uses fidelity, stability, and SHAP–LIME consistency. No expert ratings were fabricated.

### 5.2 ETI Threshold Sensitivity Analysis (`0.50`–`0.90`)

| Threshold | Auto-Accepted | Human Review | Auto % | Auto Accuracy | Errors Caught | Correct Over-Routed |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.50 | 48 | 2 | 96.0% | 64.6% | 0 / 17 | 2 / 33 |
| 0.55 | 45 | 5 | 90.0% | 64.4% | 1 / 17 | 4 / 33 |
| 0.60 | 30 | 20 | 60.0% | 60.0% | 5 / 17 | 15 / 33 |
| 0.65 | 14 | 36 | 28.0% | 64.3% | 12 / 17 | 24 / 33 |
| 0.70 | 4 | 46 | 8.0% | 75.0% | 16 / 17 | 30 / 33 |
| **0.75** | **1** | **49** | **2.0%** | **0.0%** | **16 / 17** | **33 / 33** |
| 0.80 | 1 | 49 | 2.0% | 0.0% | 16 / 17 | 33 / 33 |
| 0.85 | 1 | 49 | 2.0% | 0.0% | 16 / 17 | 33 / 33 |
| 0.90 | 0 | 50 | 0.0% | N/A | 17 / 17 | 33 / 33 |

### 5.3 ETI Effectiveness Evaluation (Actual vs. Predicted)

| Outcome Group | n | Mean ETI | Median ETI | Std |
| :--- | :---: | :---: | :---: | :---: |
| All Evaluated Samples | 50 | 0.6220 | 0.6218 | 0.0678 |
| Correct (Exact Multi-Class) | 33 | 0.6130 | 0.6082 | 0.0630 |
| Incorrect (Exact Multi-Class) | 17 | 0.6397 | 0.6344 | 0.0751 |
| Attack TP (Binary: Attack → Attack) | 32 | 0.6096 | 0.6002 | 0.0659 |
| Attack TP (Exact: Attack → Same Attack) | 26 | 0.6078 | 0.5998 | 0.0679 |
| Attack Misclassified (Attack A → Attack B) | 6 | 0.6174 | 0.6211 | 0.0616 |
| False Positive (Normal → Attack) | 3 | 0.6999 | 0.6339 | 0.1644 |
| True Negative (Normal → Normal) | 7 | 0.6320 | 0.6372 | 0.0378 |
| False Negative (Attack → Normal) | 8 | 0.6338 | 0.6400 | 0.0213 |

- **Statistical tests:** Correct vs. Incorrect Mann-Whitney `U = 227.0` (`p = 0.2777`), point-biserial `r = -0.1887` (`p = 0.1894`); Binary Attack TP vs. FP Mann-Whitney `U = 34.0` (`p = 0.4455`).
- **Research interpretation:** ETI measures *explanation reliability* (fidelity, stability, SHAP–LIME agreement), not *prediction correctness*. A model can be stably and consistently wrong (e.g., the lone sample above `0.75` is a False Positive with `ETI = 0.887`). Therefore, in this `n = 50` sample, ETI alone is not a statistically significant predictor of correctness and should be paired with calibrated confidence or uncertainty estimation rather than used solely to automate blocking.

### 5.4 Directly Measured End-to-End Per-Sample Latency (`n = 10`)

Single-sample mode (batch size 1, warm-up excluded, isolated temporary off-chain directory, local Hardhat node):

| Pipeline Stage | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | p95 (ms) | % of E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model inference | 0.505 | 0.514 | 0.257 | 0.698 | 0.654 | 0.1% |
| SHAP (orig + noisy) | 306.790 | 264.110 | 224.715 | 459.974 | 436.722 | 81.3% |
| LIME surrogate | 33.347 | 33.001 | 26.939 | 45.750 | 42.028 | 8.8% |
| ETI calculation | 0.718 | 0.640 | 0.454 | 1.133 | 1.021 | 0.2% |
| SHA-256 hashing | 0.121 | 0.096 | 0.070 | 0.319 | 0.235 | 0.0% |
| Local storage write | 2.474 | 2.420 | 1.780 | 3.352 | 3.140 | 0.7% |
| Blockchain confirm\* | 33.439 | 32.761 | 27.827 | 42.347 | 40.593 | 8.9% |
| **Sum of component means** | **377.394** | — | — | — | — | 100.0% |
| **Directly measured E2E** | **377.452** | **330.140** | **290.033** | **553.482** | **517.210** | 100.0% |

- Overhead difference (`direct_mean - sum_of_means`): **`+0.058 ms`** (per-sample mean `0.059 ms`).
- Earlier batched SHAP (`xai_timing_breakdown.json`, 50 samples in one tensor) averaged `258.54 ms/sample`, whereas single-sample online execution averaged `306.79 ms/sample`.

---

## 6. Generated Output Inventory (`results/blockchain/`)

- `model_audit_logs.csv` (30 retrospective checkpoint audit transactions)
- `decision_audit_logs.csv` (50 actual XAI/ETI decision audit transactions)
- `blockchain_transaction_metrics.csv` (450 confirmed transaction receipts)
- `throughput_results.csv` (sequential & concurrent batch sizes 10, 25, 50, 100)
- `integrity_verification_results.csv` (original vs. tampered-copy checks)
- `blockchain_summary.json` (consolidated metrics, security checks, disclosures)
- `eti_threshold_sensitivity.csv` & `eti_threshold_sensitivity.png`
- `eti_effectiveness_stats.csv`, `eti_evaluation_summary.json` & `eti_distributions.png`
- `e2e_latency_samples.csv`, `e2e_latency_summary.json` & `e2e_latency_breakdown.png`
- `blockchain_latency.png`, `blockchain_gas_usage.png`, `blockchain_throughput.png`

---

## 7. Remaining Limitations & Pending Items

1. **Development blockchain:** Local Hardhat is a single-node instant-mining chain, not a multi-node permissioned Clique PoA network; latencies do not reflect WAN or multi-validator consensus overhead.
2. **IPFS storage untested:** Only local simulated off-chain storage (`local://`) has been executed and verified. IPFS Kubo installation and decentralized pinning tests remain pending approval.
3. **Retrospective model audit timestamps:** On-chain timestamps reflect audit submission time, not the original FL training time.
4. **Synthetic throughput payloads:** Load-test TPS measurements use clearly labeled `synthetic_benchmark_payload` records and are kept separate from actual AI predictions.
5. **Small XAI evaluation sample (`n = 50`):** Insufficient statistical power to draw universal conclusions about ETI-vs-accuracy correlation; expanding to larger stratified samples across all four architectures is recommended future work.
6. **Non-blocking proof of concept:** Flagged decisions route logically to `auto_processed` vs. `human_review_required` only; no firewall/IDS blocking is executed.
7. **Version warning:** `preprocessor.joblib` was fitted with `scikit-learn 1.9.0` and loaded under `1.10.0` (`InconsistentVersionWarning`); verified bit-for-bit identical against `test_processed.csv` (`max_diff = 0.00e+00`).

---

## 8. Repository Verification & Git Status

- **30 / 30** original model checkpoints verified against `model_hashes.json`.
- **0** teammates' files modified relative to base commit `becc31f`.
- **0** credentials, private keys, or forbidden paths tracked.
- All work lives on `feature/blockchain-audit`; awaiting user approval before `git push -u origin feature/blockchain-audit`.
