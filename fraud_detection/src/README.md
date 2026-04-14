# 🛡️ Fraud Detection System for Digital Payments

A production-grade, end-to-end machine learning system that detects fraudulent
digital payment transactions in real time using **LightGBM**, **FastAPI**, and **Streamlit**.

---

## 📁 Project Structure

```
fraud_detection/
├── api/
│   ├── __init__.py
│   ├── main.py          ← FastAPI application (REST API)
│   └── schemas.py       ← Pydantic request/response models
├── dashboard/
│   └── app.py           ← Streamlit frontend dashboard
├── data/
│   └── README.txt       ← Place dataset CSV here
├── logs/
│   └── train.log        ← Generated after training
├── models/
│   ├── lgbm_fraud.pkl         ← Trained model (generated)
│   ├── encoder.pkl            ← Feature columns list (generated)
│   ├── metrics.json           ← Evaluation metrics (generated)
│   ├── feature_importance.csv ← Feature importances (generated)
│   ├── roc_curve.png          ← ROC curve plot (generated)
│   ├── pr_curve.png           ← PR curve plot (generated)
│   └── confusion_matrix.png   ← Confusion matrix plot (generated)
├── src/
│   ├── __init__.py
│   ├── config.py          ← All paths, hyperparameters, constants
│   ├── data_loader.py     ← CSV ingestion & schema validation
│   ├── feature_engineering.py ← Domain feature creation
│   ├── preprocessor.py    ← Encoding, splitting, persistence
│   ├── train.py           ← Full training pipeline (entry point)
│   ├── evaluate.py        ← Metrics, threshold tuning, plots
│   └── predict.py         ← Inference utilities (API + dashboard)
├── requirements.txt
└── README.md
```

---

## ⚙️ Prerequisites

- **macOS** (also works on Linux/Windows WSL)
- **Python 3.10 or 3.11**
- **Kaggle account** to download the dataset

---

## 🚀 Quick Start — Exact Terminal Commands

### Step 1 — Clone / navigate to project directory

```bash
cd ~
# If you received a zip, unzip it:
# unzip fraud_detection.zip && cd fraud_detection
cd fraud_detection
```

### Step 2 — Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Download the dataset

1. Go to https://www.kaggle.com/datasets/ealaxi/paysim1
2. Click **Download** (you need a free Kaggle account)
3. Unzip and move the CSV:

```bash
# Assuming the downloaded zip is in ~/Downloads
unzip ~/Downloads/archive.zip -d data/
# The CSV should now be at:
# data/PS_20174392719_1491204439457_log.csv
ls data/
```

### Step 5 — Train the model

```bash
python -m src.train
```

Expected output (takes 2–10 min depending on CPU):
```
2024-01-01 12:00:00 | INFO | Loading raw data ...
2024-01-01 12:00:05 | INFO | Loaded 6362620 rows × 11 columns
2024-01-01 12:00:05 | INFO | Class distribution — Fraud: 0.1294% | Legit: 99.8706%
...
2024-01-01 12:05:00 | INFO | Best iteration: 347
2024-01-01 12:05:02 | INFO | ROC-AUC:    0.9998
2024-01-01 12:05:02 | INFO | PR-AUC:     0.9965
2024-01-01 12:05:02 | INFO | F1-Score:   0.9312
2024-01-01 12:05:02 | INFO | Training pipeline complete ✓
```

### Step 6 — Start the FastAPI backend

Open a **new terminal tab** (`Cmd+T`), activate the env, and run:

```bash
cd ~/fraud_detection
source venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

Verify it's running:
```bash
curl http://localhost:8000/health
# → {"status":"ok","model":"LightGBM","version":"1.0.0"}
```

Interactive API docs: http://localhost:8000/docs

### Step 7 — Start the Streamlit dashboard

Open **another new terminal tab**, activate the env, and run:

```bash
cd ~/fraud_detection
source venv/bin/activate
streamlit run dashboard/app.py
```

The dashboard opens automatically at: **http://localhost:8501**

---

## 🧪 Quick Test (cURL)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "step": 1,
    "type": "TRANSFER",
    "amount": 181.00,
    "nameOrig": "C1305486145",
    "oldbalanceOrg": 181.00,
    "newbalanceOrig": 0.0,
    "nameDest": "C553264065",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

Expected response:
```json
{
  "fraud_probability": 0.982341,
  "is_fraud": true,
  "threshold": 0.4231,
  "risk_level": "CRITICAL"
}
```

---

## 📊 Model Details

| Component             | Choice                                      |
|:----------------------|:--------------------------------------------|
| Algorithm             | LightGBM (GBDT)                             |
| Class imbalance       | `scale_pos_weight` = neg/pos ratio (~772×)  |
| Validation            | Stratified 80/20 split                      |
| Early stopping        | 50 rounds on validation AUC                 |
| Threshold tuning      | Maximise F1 on validation set               |

### Engineered Features

| Feature                  | Description                                         |
|:-------------------------|:----------------------------------------------------|
| `balance_diff_orig`      | Sender balance drop                                 |
| `balance_diff_dest`      | Receiver balance gain                               |
| `error_balance_orig`     | Accounting error (sender) — ~0 in legit TX          |
| `error_balance_dest`     | Accounting error (receiver)                         |
| `amount_to_orig_ratio`   | Amount / sender's original balance                  |
| `amount_to_dest_ratio`   | Amount / receiver's balance                         |
| `orig_balance_zero`      | Flag: sender balance was 0                          |
| `dest_balance_zero`      | Flag: receiver balance was 0                        |
| `is_transfer_or_cashout` | Flag: fraud-prone transaction type                  |
| `hour_of_day`            | Hour within day (step % 24)                         |
| `day_of_week`            | Day of simulation week                              |

---

## 🔧 Troubleshooting

| Problem | Solution |
|:--------|:---------|
| `FileNotFoundError: Dataset not found` | Ensure CSV is in `data/` with exact filename |
| `ModuleNotFoundError` | Run `source venv/bin/activate` first |
| API returns 503 | Run `python -m src.train` before starting the API |
| Port 8000 in use | `lsof -ti:8000 \| xargs kill -9` |
| Port 8501 in use | `lsof -ti:8501 \| xargs kill -9` |
| Slow training | Normal — dataset has 6M rows. Takes 2–10 min. |

---

## 📜 License

MIT — free to use and modify.
