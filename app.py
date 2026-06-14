import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.preprocessing import SkewnessLogTransformer, build_pipeline, get_feature_names
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import io

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NetGuard — Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark terminal-inspired background */
    .stApp {
        background-color: #0a0e1a;
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f1629;
        border-right: 1px solid #1e2d4a;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #0f1629 0%, #162040 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #00d4ff, #0066ff);
    }
    .metric-card.threat::before {
        background: linear-gradient(90deg, #ff4444, #ff6b00);
    }
    .metric-card.safe::before {
        background: linear-gradient(90deg, #00ff88, #00cc66);
    }
    .metric-card.accuracy::before {
        background: linear-gradient(90deg, #a855f7, #6366f1);
    }
    .metric-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 8px;
    }
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 32px;
        font-weight: 600;
        color: #f1f5f9;
        line-height: 1;
    }
    .metric-sub {
        font-size: 12px;
        color: #475569;
        margin-top: 6px;
    }

    /* Section headers */
    .section-header {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #00d4ff;
        margin: 32px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #1e3a5f;
    }

    /* Prediction badge */
    .badge-ddos {
        background: rgba(255, 68, 68, 0.15);
        color: #ff6b6b;
        border: 1px solid rgba(255, 68, 68, 0.3);
        padding: 3px 10px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-benign {
        background: rgba(0, 255, 136, 0.1);
        color: #00ff88;
        border: 1px solid rgba(0, 255, 136, 0.25);
        padding: 3px 10px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
    }

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #0f1629 0%, #0a1628 50%, #0d1f3c 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 40px 48px;
        margin-bottom: 32px;
        position: relative;
        overflow: hidden;
    }
    .hero::after {
        content: '01001001 01001110 01010100 01010010 01010101 01000100 01000101';
        position: absolute;
        bottom: 12px; right: 24px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9px;
        color: #1e3a5f;
        letter-spacing: 0.1em;
    }
    .hero-title {
        font-size: 36px;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0 0 8px 0;
        letter-spacing: -0.02em;
    }
    .hero-title span {
        background: linear-gradient(90deg, #00d4ff, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #64748b;
        font-size: 15px;
        margin: 0;
        font-weight: 400;
    }

    /* Upload area */
    [data-testid="stFileUploader"] {
        background: #0f1629;
        border: 1.5px dashed #1e3a5f;
        border-radius: 12px;
        padding: 8px;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        overflow: hidden;
    }

    /* Selectbox */
    [data-testid="stSelectbox"] > div > div {
        background: #0f1629;
        border: 1px solid #1e3a5f;
        color: #e2e8f0;
    }

    /* Divider */
    hr {
        border-color: #1e2d4a;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8"),
    margin=dict(t=40, b=40, l=40, r=40),
)

@st.cache_resource
def load_models():
    """Load saved pipeline and models from disk."""
    try:
        pipeline = joblib.load("models/preprocessing_pipeline.pkl")
        lr = joblib.load("models/logistic_regression.pkl")
        rf = joblib.load("models/random_forest.pkl")
        return pipeline, lr, rf
    except FileNotFoundError as e:
        return None, None, None


def preprocess_and_predict(df_raw, pipeline, model):
    """Clean, preprocess, and predict on uploaded data."""
    df = df_raw.copy()
    df.columns = df.columns.str.strip().str.replace(' ', '_')
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].mask(df[numeric_cols] < 0)

    # Drop label if present
    label_col = None
    for col in ["Label", "label"]:
        if col in df.columns:
            label_col = col
            break

    y_true = df[label_col] if label_col else None
    X = df.drop(columns=[label_col]) if label_col else df

    X_prepared = pipeline.transform(X)
    y_pred = model.predict(X_prepared)
    y_prob = model.predict_proba(X_prepared)

    return y_pred, y_prob, y_true


def confusion_matrix_fig(y_true, y_pred):
    labels = ["BENIGN", "DDoS"]
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig = go.Figure(go.Heatmap(
        z=cm,
        x=["Predicted BENIGN", "Predicted DDoS"],
        y=["Actual BENIGN", "Actual DDoS"],
        colorscale=[[0, "#0a0e1a"], [0.5, "#1e3a5f"], [1, "#00d4ff"]],
        text=cm,
        texttemplate="%{text}",
        textfont=dict(size=20, family="JetBrains Mono", color="white"),
        showscale=False,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Confusion Matrix", font=dict(size=13, color="#64748b")),
        height=320,
    )
    return fig


def distribution_fig(y_pred):
    counts = pd.Series(y_pred).value_counts()
    colors = {"BENIGN": "#00ff88", "DDoS": "#ff4444"}

    fig = go.Figure(go.Bar(
        x=counts.index.tolist(),
        y=counts.values.tolist(),
        marker_color=[colors.get(c, "#00d4ff") for c in counts.index],
        marker_line_width=0,
        text=counts.values,
        textposition="outside",
        textfont=dict(family="JetBrains Mono", color="#94a3b8"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Prediction Distribution", font=dict(size=13, color="#64748b")),
        height=320,
        xaxis=dict(showgrid=False, color="#475569"),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4a", color="#475569"),
        bargap=0.4,
    )
    return fig


def confidence_fig(y_prob, y_pred):
    ddos_idx = 1  # DDoS is index 1
    conf = y_prob[:, ddos_idx]
    is_ddos = y_pred == "DDoS"

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=conf[~is_ddos],
        name="BENIGN",
        marker_color="rgba(0,255,136,0.5)",
        nbinsx=40,
    ))
    fig.add_trace(go.Histogram(
        x=conf[is_ddos],
        name="DDoS",
        marker_color="rgba(255,68,68,0.5)",
        nbinsx=40,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Confidence Distribution (DDoS probability)", font=dict(size=13, color="#64748b")),
        height=320,
        barmode="overlay",
        xaxis=dict(title="DDoS Confidence", showgrid=False, color="#475569"),
        yaxis=dict(title="Count", showgrid=True, gridcolor="#1e2d4a", color="#475569"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2d4a"),
    )
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 24px 0;'>
        <div style='font-family: JetBrains Mono, monospace; font-size: 11px; color: #00d4ff; letter-spacing: 0.15em;'>
            NETGUARD v1.0
        </div>
        <div style='font-size: 18px; font-weight: 700; color: #f1f5f9; margin-top: 4px;'>
            🛡️ IDS Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Model**")
    model_choice = st.selectbox(
        "Select classifier",
        ["Random Forest", "Logistic Regression"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 12px; color: #475569; line-height: 1.8;'>
        <div style='color: #64748b; font-weight: 600; margin-bottom: 8px;'>Dataset</div>
        CICIDS2017 — Friday DDoS<br>
        223,144 samples · 80 features<br><br>
        <div style='color: #64748b; font-weight: 600; margin-bottom: 8px;'>Attack Type</div>
        DDoS (Distributed Denial of Service)<br><br>
        <div style='color: #64748b; font-weight: 600; margin-bottom: 8px;'>Best Model</div>
        Random Forest · F1 ≈ 99.99%
    </div>
    """, unsafe_allow_html=True)


# ── Main ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <div class='hero-title'>Network <span>Intrusion Detection</span></div>
    <p class='hero-sub'>Upload network traffic data to detect DDoS attacks in real time · CICIDS2017 · scikit-learn</p>
</div>
""", unsafe_allow_html=True)

# Load models
pipeline, lr_model, rf_model = load_models()
model = rf_model if model_choice == "Random Forest" else lr_model

if pipeline is None:
    st.error("⚠️ Model files not found. Make sure `models/` folder contains the `.pkl` files.")
    st.info("Run the notebook first to train and save the models with `joblib.dump()`.")
    st.stop()

# File upload
st.markdown("<div class='section-header'>Upload Traffic Data</div>", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Upload a CSV file of network traffic (CICIDS2017 format)",
    type=["csv"],
    label_visibility="collapsed",
)

if uploaded_file is None:
    st.markdown("""
    <div style='text-align:center; padding: 60px 20px; color: #334155;'>
        <div style='font-size: 48px; margin-bottom: 16px;'>📡</div>
        <div style='font-size: 15px; font-weight: 500; color: #475569;'>Drop a CSV file to begin analysis</div>
        <div style='font-size: 13px; color: #334155; margin-top: 8px;'>
            Expected format: CICIDS2017 network flow features
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Analysis ───────────────────────────────────────────────────────────────────
with st.spinner("Analyzing traffic..."):
    df_raw = pd.read_csv(uploaded_file)
    y_pred, y_prob, y_true = preprocess_and_predict(df_raw, pipeline, model)

total = len(y_pred)
n_ddos = (y_pred == "DDoS").sum()
n_benign = (y_pred == "BENIGN").sum()
threat_pct = n_ddos / total * 100

# ── Metric cards ───────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Summary</div>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>Total Flows</div>
        <div class='metric-value'>{total:,}</div>
        <div class='metric-sub'>samples analyzed</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='metric-card threat'>
        <div class='metric-label'>DDoS Detected</div>
        <div class='metric-value' style='color:#ff6b6b'>{n_ddos:,}</div>
        <div class='metric-sub'>{threat_pct:.1f}% of traffic</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class='metric-card safe'>
        <div class='metric-label'>Benign Traffic</div>
        <div class='metric-value' style='color:#00ff88'>{n_benign:,}</div>
        <div class='metric-sub'>{100-threat_pct:.1f}% of traffic</div>
    </div>""", unsafe_allow_html=True)

with c4:
    avg_conf = y_prob.max(axis=1).mean() * 100
    st.markdown(f"""
    <div class='metric-card accuracy'>
        <div class='metric-label'>Avg Confidence</div>
        <div class='metric-value' style='color:#a78bfa'>{avg_conf:.1f}%</div>
        <div class='metric-sub'>{model_choice}</div>
    </div>""", unsafe_allow_html=True)

# ── Charts ─────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Analysis</div>", unsafe_allow_html=True)

if y_true is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(confusion_matrix_fig(y_true, y_pred), use_container_width=True)
    with col2:
        st.plotly_chart(distribution_fig(y_pred), use_container_width=True)
else:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(distribution_fig(y_pred), use_container_width=True)
    with col2:
        st.plotly_chart(confidence_fig(y_prob, y_pred), use_container_width=True)

# Confidence histogram always shown if labels present
if y_true is not None:
    st.plotly_chart(confidence_fig(y_prob, y_pred), use_container_width=True)

# ── Predictions table ──────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Sample Predictions</div>", unsafe_allow_html=True)

results_df = df_raw.copy()
results_df["Prediction"] = y_pred
results_df["DDoS_Confidence"] = (y_prob[:, 1] * 100).round(2)
results_df["BENIGN_Confidence"] = (y_prob[:, 0] * 100).round(2)

display_cols = ["Prediction", "DDoS_Confidence", "BENIGN_Confidence"]
extra_cols = ["Flow_Duration", "Total_Fwd_Packets", "Total_Backward_Packets", "Flow_Bytes/s"]
for col in extra_cols:
    if col in results_df.columns:
        display_cols.append(col)

st.dataframe(
    results_df[display_cols].head(50),
    use_container_width=True,
    height=300,
)

# ── Download ───────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Export</div>", unsafe_allow_html=True)

csv_buffer = io.StringIO()
results_df.to_csv(csv_buffer, index=False)

st.download_button(
    label="⬇️ Download Full Predictions CSV",
    data=csv_buffer.getvalue(),
    file_name="predictions.csv",
    mime="text/csv",
)