# MPRSS — Malware Prediction & Risk Scoring System

<p align="center">
  <strong>Hybrid Static, Behavioural, Network Anomaly, Family Clustering, and Explainable AI Platform for Android APK Threat Analysis</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white" />
  <img alt="React" src="https://img.shields.io/badge/React-18.2-61DAFB?logo=react&logoColor=black" />
  <img alt="Flask" src="https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white" />
  <img alt="Frida" src="https://img.shields.io/badge/Frida-17.17.0-EF6451" />
</p>

---

## Overview

**MPRSS (Malware Prediction & Risk Scoring System)** is a modular web-based security analysis platform for evaluating Android `.apk` packages. Instead of returning opaque binary labels (`Safe` / `Malware`) from static signatures alone, MPRSS combines **static code inspection**, **live emulator behavioural hooking**, **network flow anomaly detection**, **dual-domain family clustering**, and **per-sample Shapley explainability (XAI)** into an interpretable **0–100 risk score**.

Developed as a BS Computer Science Final Year Project at the **National University of Modern Languages (NUML), Islamabad** by **Muhammad Ameen Memon**, **Danish Rehman**, and **Muhammad Muneeb**, under the supervision of **Ms. Ayesha Zafar Jarral**.

---

## Architecture

MPRSS runs as a **React.js dashboard** communicating with **five local Flask microservices** and an **Android 11 Emulator** instrumented via **ADB**, **Frida**, and **tshark**.

```mermaid
flowchart LR
    UI["React Portal (:3000)"] -->|POST /api/analyze/full| ORCH["Module 7: Sandbox Orchestrator (:5002)"]
    ORCH -->|ADB + Frida 17.17.0| EMU["Android 11 Emulator (frida-server)"]
    ORCH -->|tshark| PCAP[".pcap Capture"]
    ORCH -->|APK| M2["Module 2: Static RF + Capability Rules (:5000)"]
    ORCH -->|API Events| M1["Module 1: Behavioural LSTM (:5003)"]
    PCAP -->|cicflowmeter| M3["Module 3: Anomaly One-Class SVM (:5001)"]
    M2 & M1 & M3 --> M6["Module 6: Composite Risk Scorer"]
    M2 & M3 --> M5["Module 5: Dual-Domain K-Means Clustering"]
    ORCH -->|active_features / events / flows| M4["Module 4: Shapley XAI Service (:5004)"]
```

---

## Core Modules

| Module | Directory | Port | Model / Technique | Purpose |
| :--- | :--- | :---: | :--- | :--- |
| **Module 1: Behavioural Analysis** | `MPRSS_Module1_Behavior_implementation` | `5003` | PyTorch LSTM (`behavior_lstm.pt`) | Scores sequences of runtime Android API calls across `44` monitored APIs (scores from `>= 1` call, with a low-evidence note below `5`). |
| **Module 2: Static Analysis** | `MPRSS_Module2_ML_Integration & Static implemetation` | `5000` | Random Forest (`permission_risk_rf.pkl`) + Capability Rules | Parses manifest permissions, intents, DEX commands, and `215` Drebin API signatures via lightweight per-DEX `Androguard` streaming + multi-pillar RAT/spyware capability checks. |
| **Module 3: Anomaly Detection** | `MPRSS_Module3_Anomaly_Detection` | `5001` | One-Class SVM (`anomaly_ocsvm.pkl`) | Extracts `56` aligned flow features from `.pcap` captures via `cicflowmeter` (`log1p` + `StandardScaler`), filtering host discovery chatter (`5353`, `1900`, `137`, `138`, multicast/broadcast). |
| **Module 4: Explainable AI (XAI)** | `MPRSS_Module4_XAI` | `5004` | Exact & Antithetic-Permutation Shapley Engine (`xai_core.py`) | Computes per-feature point attributions (`sum(points) = score - base_score`) for Static, Behavioural, and Anomaly scores without external `shap` dependencies. |
| **Module 5: Family Clustering** | `MPRSS_Module5_Family_Calssification` | *In-process* | PCA + K-Means (`k=7` static) & StandardScaler + K-Means (`k=2` flow) | Maps malicious samples to static permission/API archetypes and network traffic profiles; automatically gated to `Benign / Low Risk` when overall risk is `Low`. |
| **Module 6: Risk Scoring & Portal** | `MPRSS_Module6_PORTAL/mprss_portal` & `risk_scorer.py` | `3000` | Weighted Fusion (`0.75` Static / `0.20` Behavioural / `0.05` Anomaly) | Renormalizes weights over available signals into `0–30 SAFE (Low)`, `31–60 SUSPICIOUS (Medium)`, and `61–100 MALICIOUS (High/Critical)` with interactive live logs, gauge, breakdown, and XAI charts. |
| **Module 7: Sandbox Orchestrator** | `MPRSS_Module7_Orchestrator` | `5002` | ADB + Frida + `tshark` + Monkey | Automates preflight checks, `adb install -r -g`, `ReviewPermissionsActivity` dismissal for legacy APKs, Frida spawning/attach fallback, and traffic capture. |

---

## Repository Structure

```text
MPRSS/
├── dataset/
│   └── rawdata/                                 # Raw CIC-AndMal2017 & Android_Malware CSVs
├── MPRSS_Behavioral_Logging/                    # Standalone Frida logger & hook scripts
├── MPRSS_Module1_Behavior_implementation/       # PyTorch LSTM trainer, service (:5003), AndroCT logs
├── MPRSS_Module2_ML_Integration & Static implemetation/
│   ├── api/app.py                               # Static analysis Flask API (:5000)
│   ├── src/                                     # APKStaticParser, Drebin extractor, dataset integrator
│   └── models/                                  # permission_risk_rf.pkl, feature_columns.json
├── MPRSS_Module3_Anomaly_Detection/
│   ├── api/app.py                               # Anomaly detection Flask API (:5001)
│   ├── src/                                     # FlowFeatureExtractor, AnomalyModelTrainer
│   └── models/                                  # anomaly_ocsvm.pkl, anomaly_scaler.pkl
├── MPRSS_Module4_XAI/                           # Shapley XAI engine & Flask API (:5004)
├── MPRSS_Module5_Family_Calssification/         # Static (k=7) & Flow (k=2) K-Means trainers & artifacts
├── MPRSS_Module6_PORTAL/mprss_portal/           # React.js frontend (:3000)
├── MPRSS_Module7_Orchestrator/                  # Sandbox orchestrator (:5002), risk_scorer.py, family_predictor.py
└── README.md
```

---

## Prerequisites

* **OS:** Windows 10/11
* **Python:** `3.12+` (verified on Python `3.14`)
* **Node.js:** `18.x+` & `npm` (for React Portal)
* **Android SDK Platform-Tools & Emulator:** Rootable Google APIs system image (Android 11 `x86_64` verified)
* **Frida:** `frida == 17.17.0` on PC and matching `frida-server 17.17.0` pushed to `/data/local/tmp/frida-server`
* **Wireshark:** `tshark.exe` installed (default path: `C:\Program Files\Wireshark\tshark.exe`)

> **Important:** Verify paths near the top of `MPRSS_Module7_Orchestrator/module7_orchestrator.py` (`ADB_PATH`, `TSHARK_PATH`, `FRIDA_SERVER_PATH`) match your local machine.

---

## Installation & Running Locally

### 1. Install Python Dependencies
Install required packages across modules:
```powershell
pip install flask flask-cors requests joblib numpy pandas scikit-learn torch androguard scapy cicflowmeter frida loguru matplotlib
```

### 2. Install Frontend Dependencies
```powershell
cd MPRSS_Module6_PORTAL\mprss_portal
npm install
cd ..\..
```

### 3. Prepare the Android Emulator
Start a rooted **Google APIs** emulator (without Play Store lock), then ensure `frida-server` is installed at `/data/local/tmp/frida-server` (`chmod 755`). The orchestrator's `preflight_check()` automatically runs `adb root`, `setenforce 0`, and starts `frida-server` if needed.

### 4. Start All Microservices (5 Terminals) + Frontend

**Terminal 1 — Module 2: Static Analysis (`:5000`)**
```powershell
cd "MPRSS_Module2_ML_Integration & Static implemetation"
python api\app.py
```

**Terminal 2 — Module 3: Network Anomaly (`:5001`)**
```powershell
cd MPRSS_Module3_Anomaly_Detection
python api\app.py
```

**Terminal 3 — Module 1: Behavioural LSTM (`:5003`)**
```powershell
cd MPRSS_Module1_Behavior_implementation
python behavior_service.py
```

**Terminal 4 — Module 4: Explainable AI (`:5004`)**
```powershell
cd MPRSS_Module4_XAI
python xai_service.py
```

**Terminal 5 — Module 7: Sandbox Orchestrator (`:5002`)**
```powershell
cd MPRSS_Module7_Orchestrator
python module7_orchestrator.py
```

**Terminal 6 — Module 6: React Portal (`:3000`)**
```powershell
cd MPRSS_Module6_PORTAL\mprss_portal
npm start
```

Open **`http://localhost:3000`** in your browser and upload an `.apk` file.

---

## Retraining the Models

Each trainer uses relative `datasets/`, `models/`, and `logs/` paths, so run it from inside its module folder and sync updated model files to consumer services (`Module 4` and `Module 7`).

```powershell
# 1. Rebuild clean raw-unit merged_dataset.csv (time converted us -> s)
cd "MPRSS_Module2_ML_Integration & Static implemetation"
python src\dataset_integrator.py
Copy-Item "datasets\merged_dataset.csv" "..\MPRSS_Module3_Anomaly_Detection\datasets\merged_dataset.csv" -Force
Copy-Item "datasets\merged_dataset.csv" "..\MPRSS_Module5_Family_Calssification\datasets\merged_dataset.csv" -Force

# 2. Retrain Module 2 Static RF & sync to XAI
python src\risk_model_trainer.py
Copy-Item "models\permission_risk_rf.pkl" "..\MPRSS_Module4_XAI\models\" -Force
Copy-Item "models\feature_columns.json" "..\MPRSS_Module4_XAI\models\" -Force
cd ..

# 3. Retrain Module 3 Anomaly OCSVM & sync to XAI
cd MPRSS_Module3_Anomaly_Detection
python src\anomaly_model_trainer.py
Copy-Item "models\anomaly_ocsvm.pkl" "..\MPRSS_Module4_XAI\models\" -Force
Copy-Item "models\anomaly_scaler.pkl" "..\MPRSS_Module4_XAI\models\" -Force
Copy-Item "models\anomaly_feature_columns.json" "..\MPRSS_Module4_XAI\models\" -Force
cd ..

# 4. Retrain Module 5 Family Clustering & sync to Orchestrator
cd MPRSS_Module5_Family_Calssification
python static_family_cluster_trainer.py
python flow_family_cluster_trainer.py
Copy-Item "models\*" "..\MPRSS_Module7_Orchestrator\models\" -Force
cd ..
```

> **Note:** After retraining Module 5, verify `cluster_interpretations` inside `models/static_family_metadata.json` and `models/flow_family_metadata.json` and update `STATIC_CLUSTER_LABELS` / `FLOW_CLUSTER_LABELS` in `MPRSS_Module7_Orchestrator/family_predictor.py` if cluster IDs shift.

---

## Evaluation Summary

### Model Benchmarks
* **Module 2 (Static RF on cleaned deduplicated Drebin-215, `n=1,451` test split):**
  * **Accuracy:** `97.11%` | **Precision:** `96.59%` | **Recall:** `90.96%` | **F1-Score:** `93.69%`
* **Module 1 (Behavioural LSTM on AndroCT 2018–2019 traces, `n=1,088` apps):**
  * **5-Fold Group-Aware CV Balanced Accuracy:** `87.5% (±7.0%)` | **Cross-Year:** `64.2%–69.6%`
* **Module 3 (Anomaly One-Class SVM on raw-unit `merged_dataset.csv`, `56` aligned features):**
  * **Held-out Benign FPR:** `4.81%` | **ROC-AUC:** `0.5491`
* **Module 5 (Unsupervised K-Means):**
  * **Static (`k=7`):** Silhouette `0.1836` | **Flow (`k=2`):** Silhouette `0.3371`

### End-to-End Real APK Verification

| Sample APK | Type | Static Score (`RF` / `Cap`) | Combined Score | Portal Verdict |
| :--- | :--- | :---: | :---: | :---: |
| `org.fdroid.fdroid` | Benign | `6` (`6 / 0`) | `8.23` (`Low`) | **SAFE** |
| `org.videolan.vlc` | Benign | `4` (`4 / 0`) | `5.94` (`Low`) | **SAFE** |
| `ch.protonvpn.android` | Benign | `0` (`0 / 0`) | `2.50` (`Low`) | **SAFE** |
| `com.shatteredpixel.shatteredpixeldungeon` | Benign | `4` (`4 / 0`) | `6.25` (`Low`) | **SAFE** |
| `com.unciv.app` | Benign | `4` (`4 / 0`) | `6.25` (`Low`) | **SAFE** |
| `com.android.insecurebankv2` | Vulnerable | `68` (`2 / 68`) | `66.52` (`High`) | **MALICIOUS** |
| `com.example.reverseshell2` | Malicious RAT | `92` (`9 / 92`) | `72.64` (`High`) | **MALICIOUS** |

---

## Known Limitations & Future Work

* **Dataset Modernization:** Module 2's Random Forest is still trained on 2012 Drebin-215 features (supplemented by multi-pillar static capability rules for modern `androidx`/`kotlin` apps). Retraining on a large modern labeled APK corpus is planned for future work.
* **Network Anomaly Domain Gap:** Live captures via Python `cicflowmeter` differ from 2017 Java CICFlowMeter CSVs (`AUC = 0.5491`), so Module 3 carries a conservative `5%` fusion weight until retrained directly on isolated emulator captures (`-tcpdump`).
* **Portal Features:** PDF report export, user/admin authentication, and persistent database history (`SQLite`/`MySQL`) are planned enhancements.

---

## Contributors

* **Muhammad Muneeb** (3066)
* **Danish Rehman** (3104)
* **Muhammad Ameen Memon** (3077)
* **Supervisor:** Ms. Ayesha Zafar Jarral — Department of Computer Science, NUML Islamabad
