"""
Streamlit Fraud Detection Dashboard
====================================
Features:
  • Real-time single transaction prediction (calls FastAPI /predict)
  • Batch scoring via CSV upload
  • Analytics tab with fraud distribution and feature insights
  • Model metrics viewer

Run:
    streamlit run dashboard/app.py
"""
import json
import os
import sys
from pathlib import Path
from io import StringIO

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ── Ensure project root is on path ────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Config ────────────────────────────────────────────────────────────────────
API_URL       = os.getenv("API_URL", "http://localhost:8000")
MODELS_DIR    = Path(__file__).resolve().parent.parent / "models"
METRICS_PATH  = MODELS_DIR / "metrics.json"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .metric-card {
        background: #f8faff; border-radius: 12px; padding: 1rem 1.2rem;
        border-left: 4px solid #0f3460; margin-bottom: 0.5rem;
    }
    .fraud-badge {
        background: #ff4b4b; color: white; padding: 6px 18px;
        border-radius: 20px; font-weight: 700; font-size: 1.1rem;
    }
    .safe-badge {
        background: #21c55d; color: white; padding: 6px 18px;
        border-radius: 20px; font-weight: 700; font-size: 1.1rem;
    }
    .risk-critical { color: #ff4b4b; font-weight: 700; }
    .risk-high     { color: #ff8c00; font-weight: 700; }
    .risk-medium   { color: #f5a623; font-weight: 700; }
    .risk-low      { color: #21c55d; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { padding: 10px 24px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Fraud Detection")
    st.markdown("---")
    st.markdown(f"**API Endpoint:** `{API_URL}`")

    if st.button("🔍 Check API Health"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            if r.status_code == 200:
                data = r.json()
                st.success(f"✅ API Online | Model: {data.get('model')}")
            else:
                st.error(f"API returned {r.status_code}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API.\nStart it with:\n`uvicorn api.main:app --reload`")

    st.markdown("---")
    st.markdown("### 📊 Model Info")
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
        st.metric("ROC-AUC",  f"{metrics.get('roc_auc', 'N/A'):.4f}")
        st.metric("PR-AUC",   f"{metrics.get('pr_auc', 'N/A'):.4f}")
        st.metric("F1-Score", f"{metrics.get('f1_score', 'N/A'):.4f}")
        st.metric("Precision",f"{metrics.get('precision', 'N/A'):.4f}")
        st.metric("Recall",   f"{metrics.get('recall', 'N/A'):.4f}")
        threshold = metrics.get("best_threshold", 0.5)
        st.metric("Threshold",f"{threshold:.4f}")
    else:
        st.warning("No metrics found.\nRun training first.")


# ── Main header ───────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🛡️ Fraud Detection System</p>',
            unsafe_allow_html=True)
st.markdown("*Real-time fraud scoring for digital payment transactions*")
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔎 Single Transaction",
    "📂 Batch Scoring",
    "📈 Analytics & Metrics",
])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Transaction Prediction
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Submit a Transaction for Fraud Scoring")
    st.markdown("Fill in the transaction details below and click **Analyse**.")

    col1, col2 = st.columns(2)

    with col1:
        step   = st.number_input("Step (hour)",        min_value=1,   max_value=743,  value=1)
        tx_type= st.selectbox("Transaction Type",
                              ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"])
        amount = st.number_input("Amount ($)",         min_value=0.0, max_value=1e8,  value=181.0, step=0.01)
        name_orig = st.text_input("Sender Account",    value="C1305486145")
        name_dest = st.text_input("Receiver Account",  value="C553264065")

    with col2:
        old_bal_orig = st.number_input("Sender Balance (Before)",   min_value=0.0, value=181.0,   step=0.01)
        new_bal_orig = st.number_input("Sender Balance (After)",    min_value=0.0, value=0.0,     step=0.01)
        old_bal_dest = st.number_input("Receiver Balance (Before)", min_value=0.0, value=0.0,     step=0.01)
        new_bal_dest = st.number_input("Receiver Balance (After)",  min_value=0.0, value=0.0,     step=0.01)

    if st.button("🔍 Analyse Transaction", type="primary", use_container_width=True):
        payload = {
            "step":           int(step),
            "type":           tx_type,
            "amount":         float(amount),
            "nameOrig":       name_orig,
            "oldbalanceOrg":  float(old_bal_orig),
            "newbalanceOrig": float(new_bal_orig),
            "nameDest":       name_dest,
            "oldbalanceDest": float(old_bal_dest),
            "newbalanceDest": float(new_bal_dest),
        }
        try:
            with st.spinner("Scoring transaction …"):
                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=10,
                )

            if response.status_code == 200:
                result = response.json()
                prob   = result["fraud_probability"]
                fraud  = result["is_fraud"]
                risk   = result["risk_level"]

                st.markdown("---")
                r1, r2, r3 = st.columns(3)

                with r1:
                    label = "🚨 FRAUD" if fraud else "✅ LEGITIMATE"
                    badge_class = "fraud-badge" if fraud else "safe-badge"
                    st.markdown(f'<span class="{badge_class}">{label}</span>',
                                unsafe_allow_html=True)

                with r2:
                    st.metric("Fraud Probability", f"{prob * 100:.2f}%")

                with r3:
                    risk_class = f"risk-{risk.lower()}"
                    st.markdown(f"**Risk Level:** <span class='{risk_class}'>{risk}</span>",
                                unsafe_allow_html=True)

                # Probability bar
                st.markdown("#### Confidence Meter")
                st.progress(min(prob, 1.0))

                # Details
                with st.expander("📋 Raw API Response"):
                    st.json(result)

            elif response.status_code == 503:
                st.error("⚠️ Model not loaded. Please run the training pipeline first.")
            else:
                st.error(f"API Error {response.status_code}: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot reach the API. Make sure it's running:\n"
                     "```bash\nuvicorn api.main:app --reload --port 8000\n```")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch CSV Scoring
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Batch Transaction Scoring")
    st.markdown(
        "Upload a CSV with columns: "
        "`step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, "
        "nameDest, oldbalanceDest, newbalanceDest`"
    )

    sample_csv = """step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest
1,TRANSFER,181.0,C1305486145,181.0,0.0,C553264065,0.0,0.0
1,PAYMENT,9839.64,C1231006815,170136.0,160296.36,M1979787155,0.0,0.0
1,CASH_OUT,181.0,C840083671,181.0,0.0,C38997010,21182.0,0.0
"""
    st.download_button(
        "📥 Download Sample CSV",
        data=sample_csv,
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        st.markdown(f"**Loaded {len(df_upload)} transactions.**")
        st.dataframe(df_upload.head(10), use_container_width=True)

        required_cols = {
            "step", "type", "amount", "nameOrig", "oldbalanceOrg",
            "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"
        }
        missing = required_cols - set(df_upload.columns)
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            if st.button("🚀 Score All Transactions", type="primary"):
                records = df_upload[list(required_cols)].to_dict(orient="records")
                # Ensure correct types
                for r in records:
                    r["step"] = int(r["step"])

                progress_bar = st.progress(0)
                status_text  = st.empty()

                # Send in chunks of 100
                chunk_size = 100
                all_results = []
                chunks = [records[i:i+chunk_size] for i in range(0, len(records), chunk_size)]

                try:
                    for idx, chunk in enumerate(chunks):
                        resp = requests.post(
                            f"{API_URL}/predict/batch",
                            json=chunk,
                            timeout=30,
                        )
                        if resp.status_code == 200:
                            all_results.extend(resp.json()["results"])
                        progress_bar.progress((idx + 1) / len(chunks))
                        status_text.text(f"Processing chunk {idx+1}/{len(chunks)} …")

                    # Build results dataframe
                    rows = []
                    for item in all_results:
                        pred = item.get("prediction", {})
                        inp  = item.get("input", {})
                        rows.append({
                            "type":              inp.get("type"),
                            "amount":            inp.get("amount"),
                            "fraud_probability": pred.get("fraud_probability"),
                            "is_fraud":          pred.get("is_fraud"),
                            "risk_level":        pred.get("risk_level"),
                        })

                    df_results = pd.DataFrame(rows)
                    status_text.success(f"✅ Scored {len(df_results)} transactions.")

                    # Summary metrics
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total", len(df_results))
                    c2.metric("Fraud Flagged", int(df_results["is_fraud"].sum()))
                    c3.metric("Fraud Rate",
                              f"{df_results['is_fraud'].mean()*100:.2f}%")
                    c4.metric("Avg Fraud Prob",
                              f"{df_results['fraud_probability'].mean():.4f}")

                    # Results table
                    def style_row(row):
                        if row["is_fraud"]:
                            return ["background-color: #ffe5e5"] * len(row)
                        return [""] * len(row)

                    st.dataframe(
                        df_results.style.apply(style_row, axis=1),
                        use_container_width=True,
                    )

                    # Download results
                    csv_out = df_results.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results CSV",
                        data=csv_out,
                        file_name="fraud_predictions.csv",
                        mime="text/csv",
                    )

                except requests.exceptions.ConnectionError:
                    st.error("❌ API not reachable. Start it first.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Analytics & Metrics
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Model Performance & Analytics")

    col_left, col_right = st.columns([1, 1])

    # ── Model metrics ─────────────────────────────────────────────────────────
    with col_left:
        st.markdown("#### 📊 Validation Metrics")
        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                metrics = json.load(f)

            metric_labels = {
                "roc_auc":   ("ROC-AUC",   "Higher is better (1.0 = perfect)"),
                "pr_auc":    ("PR-AUC",    "Key for imbalanced datasets"),
                "f1_score":  ("F1-Score",  "Harmonic mean of precision & recall"),
                "precision": ("Precision", "Correct fraud flags / total flags"),
                "recall":    ("Recall",    "Caught fraud / total actual fraud"),
            }
            for key, (label, help_text) in metric_labels.items():
                val = metrics.get(key, "N/A")
                st.metric(label=label, value=f"{val:.4f}" if isinstance(val, float) else val,
                          help=help_text)

            cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            st.markdown("#### 🔲 Confusion Matrix")
            cm_df = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=["Actual Legit", "Actual Fraud"],
                columns=["Predicted Legit", "Predicted Fraud"],
            )
            st.dataframe(cm_df.style.background_gradient(cmap="Blues"),
                         use_container_width=True)
        else:
            st.info("No metrics file found. Run training first.")

    # ── Saved plots ───────────────────────────────────────────────────────────
    with col_right:
        roc_img = MODELS_DIR / "roc_curve.png"
        pr_img  = MODELS_DIR / "pr_curve.png"

        if roc_img.exists():
            st.markdown("#### 📈 ROC Curve")
            st.image(str(roc_img), use_container_width=True)

        if pr_img.exists():
            st.markdown("#### 📈 Precision-Recall Curve")
            st.image(str(pr_img), use_container_width=True)

    # ── Feature importance ────────────────────────────────────────────────────
    fi_path = MODELS_DIR / "feature_importance.csv"
    if fi_path.exists():
        st.markdown("---")
        st.markdown("#### 🏆 Top Feature Importances")
        fi_df = pd.read_csv(fi_path, index_col=0).squeeze("columns")
        fi_df = fi_df.sort_values(ascending=False).head(20)
        fi_df_display = fi_df.reset_index()
        fi_df_display.columns = ["Feature", "Importance"]

        st.bar_chart(fi_df_display.set_index("Feature")["Importance"])

    # ── Dataset overview ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📋 About the Dataset — PaySim")
    st.markdown("""
| Field           | Description                                      |
|:----------------|:-------------------------------------------------|
| `step`          | Hour of simulation (1–743)                       |
| `type`          | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER      |
| `amount`        | Transaction amount (USD)                         |
| `nameOrig`      | Sender account ID                                |
| `oldbalanceOrg` | Sender balance before transaction                |
| `newbalanceOrig`| Sender balance after transaction                 |
| `nameDest`      | Receiver account ID                              |
| `isFraud`       | Ground truth fraud label (target)                |

**Note:** Fraud only occurs in `TRANSFER` and `CASH_OUT` transaction types.
Severe class imbalance (~0.13% fraud) handled via `scale_pos_weight` in LightGBM.
    """)
