# Federated Learning-Based Network Intrusion Detection System (NIDS)

A decentralized Network Intrusion Detection System (NIDS) built with **PyTorch** and **Flower (`flwr`)** using the **NSL-KDD** benchmark dataset. The system simulates five independent institutions training local deep learning models on Non-IID network traffic partitions generated via a Dirichlet distribution ($\alpha = 0.5$), aggregated on a central server using the **FedAvg** algorithm.

---

## Features

- **Zero-Leakage Preprocessing:** Cleans `KDDTrain+` (125,973 records) and `KDDTest+` (22,543 records), groups 39+ attack types into 5 classes (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`), and fits `StandardScaler` and `OneHotEncoder` strictly on training data (122 encoded features).
- **Non-IID Data Simulation:** Partitions training records across 5 simulated institutions (`Institution A`–`Institution E`) using a class-wise Dirichlet distribution ($\alpha = 0.5$, `seed = 42`) and generates distribution tables and stacked bar charts.
- **Multi-Architecture Benchmarking:** Supports four PyTorch neural architectures under identical federated conditions:
  - **MLP** (Multi-Layer Perceptron)
  - **CNN-GRU** (1D Convolutional + Gated Recurrent Unit)
  - **CNN-BiLSTM** (1D Convolutional + Bidirectional LSTM)
  - **TabNet** (Sparsemax Attentive Tabular Network)
- **Decentralized Multi-Process Execution:** Runs 5 independent institutional client processes communicating with a central `FedAvg` aggregation server over gRPC.
- **Cryptographic Checkpointing & Evaluation:** Saves round-by-round global checkpoints (`saved_models/<model>/`), computes SHA-256 hashes (`model_hashes.json`) for integrity verification, and evaluates Accuracy, Precision, Recall, Weighted F1, and Macro F1 on `KDDTest+`.

---

## Project Structure


FYP/
├── dataset/
│   ├── KDDTrain+.csv                 # Raw NSL-KDD training dataset
│   ├── KDDTest+.csv                  # Raw NSL-KDD testing dataset
│   ├── processed/                    # Scaled & encoded train/test CSVs + fitted preprocessor
│   └── clients/                      # Non-IID partitions (client_1.csv .. client_5.csv)
│
├── preprocessing/
│   ├── preprocess.py                 # Cleaning, 5-class mapping, scaling & one-hot encoding
│   └── dirichlet_partition.py        # Class-wise Dirichlet (α = 0.5) partitioning & visualization
│
├── models/
│   ├── mlp_model.py                  # NIDS_MLP, parameter helpers, SHA-256 utility & model factory
│   ├── cnn_gru.py                    # 1D-CNN + GRU architecture
│   ├── cnn_bilstm.py                 # 1D-CNN + BiLSTM architecture
│   └── tabnet_model.py               # Pure-PyTorch TabNet architecture
│
├── clients/
│   ├── fl_client.py                  # Shared Flower NumPyClient local training & evaluation logic
│   ├── client_1.py                   # Institution A client entrypoint
│   ├── client_2.py                   # Institution B client entrypoint
│   ├── client_3.py                   # Institution C client entrypoint
│   ├── client_4.py                   # Institution D client entrypoint
│   └── client_5.py                   # Institution E client entrypoint
│
├── server/
│   └── server.py                     # Custom FedAvg strategy with checkpointing & KDDTest+ eval
│
├── results/                          # Distribution tables, per-model metrics, comparison CSV & plots
├── saved_models/                     # Round-wise global .pt checkpoints & SHA-256 hashes
├── main.py                           # Multi-process FL launcher for a single architecture
├── compare_models.py                 # Automated benchmark runner across all 4 architectures
└── README.md



---

## Installation

1. **Clone the repository:**
```bash
git clone [https://github.com/aungshusmitadasgupta3-source/](https://github.com/aungshusmitadasgupta3-source/)<your-repo-name>.git
cd <your-repo-name>



2. **Install dependencies:**
```bash
pip install pandas numpy scikit-learn matplotlib torch flwr joblib



3. **Download the NSL-KDD dataset** into `dataset/` (if not already present):
```powershell
mkdir -Force dataset
Invoke-WebRequest -Uri "[https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt](https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt)" -OutFile "dataset\KDDTrain+.csv"
Invoke-WebRequest -Uri "[https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt](https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt)" -OutFile "dataset\KDDTest+.csv"




---

## Usage

### Step 1: Preprocess & Partition the Dataset

Run preprocessing to clean, encode, and scale the NSL-KDD records, then partition the training set across 5 clients using Dirichlet ($\alpha = 0.5$):

```bash
python preprocessing/preprocess.py
python preprocessing/dirichlet_partition.py

```

**Outputs:**

* `dataset/processed/train_processed.csv` & `test_processed.csv`
* `dataset/clients/client_1.csv` through `client_5.csv`
* `results/client_distribution.csv` & `results/client_distribution.png`

---

### Step 2: Train a Single Federated Model

Run the 5-client, 5-round Federated Learning pipeline with a chosen model (`mlp`, `cnn_gru`, `cnn_bilstm`, or `tabnet`):

```bash
python main.py --model mlp --rounds 5

```

Replace `mlp` with `cnn_gru`, `cnn_bilstm`, or `tabnet` to train any other architecture.

---

### Step 3: Benchmark & Compare All Four Models

Run all four models sequentially under identical Non-IID partitions and generate a side-by-side comparison table and bar chart:

```bash
python compare_models.py

```

**Outputs:**

* `results/metrics_<model>.csv` & `results/curves_<model>.png`
* `results/model_comparison.csv` & `results/model_comparison.png`
* `saved_models/<model>/global_model_round_<r>.pt` & `model_hashes.json`


## Non-IID Client Distribution ($\alpha = 0.5$, Seed = 42)

| Client | Total Records | Normal | DoS | Probe | R2L | U2R |
| --- | --- | --- | --- | --- | --- | --- |
| **Client 1 (Institution A)** | 56,687 | 52,346 | 1,770 | 2,063 | 508 | 0 |
| **Client 2 (Institution B)** | 17,778 | 25 | 13,417 | 4,299 | 19 | 18 |
| **Client 3 (Institution C)** | 8,197 | 456 | 5,440 | 1,972 | 325 | 4 |
| **Client 4 (Institution D)** | 16,024 | 10,488 | 3,419 | 1,958 | 140 | 19 |
| **Client 5 (Institution E)** | 27,287 | 4,028 | 21,881 | 1,364 | 3 | 11 |

## Step 4: Blockchain Audit Logging & Off-Chain Storage

Phase 6 / Step 4 integrates an immutable **Solidity (`AuditLogger.sol`)** smart contract deployed on a local **Hardhat** development blockchain (`127.0.0.1:8545`, Chain ID `31337`), **Web3.py**, **SHA-256** verification, and **local simulated off-chain storage** (with an optional local **IPFS Kubo** adapter).

See [blockchain/README.md](blockchain/README.md) for complete setup, deployment, auditing, verification, testing, and benchmarking instructions.

Quick start:

```powershell
# 1. Start local Hardhat node (Terminal 1)
cd blockchain
npx hardhat node --hostname 127.0.0.1 --port 8545

# 2. Deploy, audit all 30 existing checkpoints, verify integrity & benchmark (Terminal 2)
blockchain\.venv\Scripts\python.exe blockchain\deploy.py
blockchain\.venv\Scripts\python.exe blockchain\model_audit.py --run-id retrospective_audit_v1
blockchain\.venv\Scripts\python.exe blockchain\verify_integrity.py
blockchain\.venv\Scripts\python.exe blockchain\benchmark.py --batch-sizes 10 25 50 100
```

Blockchain logging during future FL training is **disabled by default** and can be opted into via:

```powershell
python main.py --model mlp --rounds 5 --enable-blockchain --blockchain-run-id fl_live_v1
```

> **Note:** Local Hardhat is a single-node development chain (not a multi-node permissioned Clique PoA network). Local simulated off-chain storage is the tested default; the IPFS Kubo adapter is implemented for future local-daemon use only.

## Roadmap

* [x] **Phase 1 & 2:** NSL-KDD preprocessing and Dirichlet ($\alpha = 0.5$) Non-IID partitioning
* [x] **Phase 3 & 4:** Multi-process Flower (`FedAvg`) pipeline, SHA-256 model checkpointing, and 4-model comparative benchmarking
* [x] **Phase 5:** Post-hoc Explainable AI (**SHAP** & **LIME**) and **Explainability Trust Index (ETI)** evaluation (with per-sample export hook added for audit logging)
* [x] **Phase 6:** Smart contract (`AuditLogger.sol`), Web3.py integration, retrospective audit of 30 checkpoints, local simulated off-chain storage, integrity verification, and benchmarking (optional IPFS Kubo adapter awaiting local daemon)
