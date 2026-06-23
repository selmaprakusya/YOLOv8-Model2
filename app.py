from pathlib import Path
from datetime import datetime
import io
import base64

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import onnxruntime as ort
import plotly.graph_objects as go
import plotly.express as px


# =========================================================
# APP CONFIG
# =========================================================
st.set_page_config(
    page_title="SolarGuard AI",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "best.onnx"

CLASS_NAMES = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered"
]

CLASS_DISPLAY = {
    "Bird-drop": "Bird Drop",
    "Clean": "Clean",
    "Dusty": "Dusty",
    "Electrical-damage": "Electrical Damage",
    "Physical-Damage": "Physical Damage",
    "Snow-Covered": "Snow Covered"
}

MODEL_ACCURACY = 90.23
TOP1_ACCURACY = 90.20
TOP5_ACCURACY = 99.20
TRAIN_IMAGES = 619
VAL_IMAGES = 133
TEST_IMAGES = 133
INPUT_SIZE = 224
MODEL_NAME = "YOLOv8m Classification"
DEPLOYMENT_FORMAT = "ONNX Runtime"

PERFORMANCE_DATA = [
    {"Class": "Bird Drop", "Precision": 85.71, "Recall": 96.77, "F1-Score": 90.91, "Support": 31},
    {"Class": "Clean", "Precision": 92.86, "Recall": 89.66, "F1-Score": 91.23, "Support": 29},
    {"Class": "Dusty", "Precision": 92.31, "Recall": 82.76, "F1-Score": 87.27, "Support": 29},
    {"Class": "Electrical Damage", "Precision": 100.00, "Recall": 93.33, "F1-Score": 96.55, "Support": 15},
    {"Class": "Physical Damage", "Precision": 80.00, "Recall": 72.73, "F1-Score": 76.19, "Support": 11},
    {"Class": "Snow Covered", "Precision": 90.00, "Recall": 100.00, "F1-Score": 94.74, "Support": 18},
]
PERF_DF = pd.DataFrame(PERFORMANCE_DATA)

CLASS_DETAILS = {
    "Bird-drop": {
        "severity": "Medium",
        "risk": "Kotoran burung dapat menutup sebagian permukaan panel dan memicu hotspot lokal.",
        "action": "Bersihkan area yang terkena kotoran. Lakukan inspeksi visual setelah panel kering."
    },
    "Clean": {
        "severity": "Low",
        "risk": "Panel terdeteksi dalam kondisi bersih dan tidak menunjukkan indikasi kerusakan visual.",
        "action": "Lanjutkan pemantauan berkala. Tidak perlu tindakan korektif segera."
    },
    "Dusty": {
        "severity": "Medium",
        "risk": "Debu dapat mengurangi penyerapan cahaya dan menurunkan efisiensi produksi energi.",
        "action": "Jadwalkan pembersihan panel. Prioritaskan jika panel berada di area berdebu."
    },
    "Electrical-damage": {
        "severity": "High",
        "risk": "Indikasi kerusakan listrik dapat berhubungan dengan hotspot, koneksi bermasalah, atau potensi gangguan sistem.",
        "action": "Lakukan inspeksi teknis oleh teknisi listrik. Hindari perbaikan tanpa prosedur keselamatan."
    },
    "Physical-Damage": {
        "severity": "High",
        "risk": "Kerusakan fisik dapat memengaruhi struktur panel dan menurunkan keandalan sistem.",
        "action": "Lakukan pemeriksaan fisik. Pertimbangkan perbaikan atau penggantian panel jika kerusakan berat."
    },
    "Snow-Covered": {
        "severity": "Medium",
        "risk": "Salju menutup permukaan panel dan dapat menghentikan produksi energi sementara.",
        "action": "Bersihkan salju dengan alat yang aman agar permukaan panel tidak tergores."
    }
}


# =========================================================
# STYLE
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(56, 189, 248, 0.18), transparent 32%),
        radial-gradient(circle at top right, rgba(34, 197, 94, 0.10), transparent 30%),
        linear-gradient(135deg, #020617 0%, #0f172a 55%, #111827 100%);
    color: #f8fafc;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
    max-width: 1280px;
}

section[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.94);
    border-right: 1px solid rgba(148, 163, 184, 0.16);
}

section[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

[data-testid="stFileUploader"] {
    background: rgba(15, 23, 42, 0.72);
    border: 1px dashed rgba(56, 189, 248, 0.55);
    border-radius: 22px;
    padding: 18px;
}

.hero {
    border: 1px solid rgba(148, 163, 184, 0.20);
    background:
        linear-gradient(135deg, rgba(37, 99, 235, 0.85), rgba(14, 165, 233, 0.70)),
        radial-gradient(circle at top right, rgba(255,255,255,0.25), transparent 28%);
    border-radius: 30px;
    padding: 30px 34px;
    box-shadow: 0 24px 80px rgba(2, 6, 23, 0.45);
    margin-bottom: 22px;
}

.hero-title {
    font-size: 42px;
    line-height: 1.08;
    margin: 0;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #ffffff;
}

.hero-subtitle {
    color: rgba(255,255,255,0.88);
    font-size: 16px;
    margin-top: 10px;
    max-width: 720px;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 8px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 16px;
}

.card {
    background: rgba(15, 23, 42, 0.74);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 24px;
    padding: 22px;
    box-shadow: 0 16px 50px rgba(2, 6, 23, 0.30);
    backdrop-filter: blur(14px);
}

.card-light {
    background: rgba(248, 250, 252, 0.96);
    color: #0f172a;
    border: 1px solid rgba(226, 232, 240, 0.9);
    border-radius: 24px;
    padding: 22px;
    box-shadow: 0 16px 50px rgba(2, 6, 23, 0.18);
}

.kpi-card {
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 22px;
    padding: 18px 20px;
    min-height: 126px;
    box-shadow: 0 14px 40px rgba(2, 6, 23, 0.25);
}

.kpi-label {
    font-size: 13px;
    color: #94a3b8;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.kpi-value {
    margin-top: 10px;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #f8fafc;
}

.kpi-caption {
    margin-top: 6px;
    font-size: 13px;
    color: #cbd5e1;
}

.prediction-card {
    border-radius: 28px;
    padding: 26px;
    border: 1px solid rgba(255,255,255,0.18);
    background:
        linear-gradient(135deg, rgba(14, 165, 233, 0.95), rgba(37, 99, 235, 0.92)),
        radial-gradient(circle at top right, rgba(255,255,255,0.22), transparent 30%);
    box-shadow: 0 20px 70px rgba(14, 165, 233, 0.16);
    color: #ffffff;
}

.prediction-label {
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.86);
}

.prediction-main {
    font-size: 42px;
    line-height: 1.05;
    font-weight: 850;
    letter-spacing: -0.04em;
    margin-top: 8px;
    color: #ffffff;
}

.prediction-confidence {
    font-size: 18px;
    font-weight: 700;
    margin-top: 16px;
    color: #ffffff;
}

.status-pill {
    display: inline-flex;
    padding: 7px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 800;
    color: #0f172a;
    margin-top: 14px;
}

.section-title {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin: 10px 0 12px 0;
}

.section-caption {
    color: #94a3b8;
    font-size: 14px;
    margin-top: -6px;
    margin-bottom: 14px;
}

.info-box {
    background: rgba(2, 6, 23, 0.42);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 16px;
    color: #dbeafe;
}

.info-title {
    font-size: 14px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 6px;
}

.info-text {
    color: #cbd5e1;
    font-size: 14px;
    line-height: 1.55;
}

.table-wrap {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 22px;
    padding: 18px;
}

.footer {
    margin-top: 28px;
    padding: 18px;
    color: #94a3b8;
    text-align: center;
    border-top: 1px solid rgba(148, 163, 184, 0.18);
    font-size: 13px;
}

.small-muted {
    color: #94a3b8;
    font-size: 13px;
}

.class-chip {
    display: inline-block;
    padding: 8px 12px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.22);
    color: #dbeafe;
    font-size: 13px;
    font-weight: 700;
    margin: 3px 4px 3px 0;
}

.stDataFrame {
    border-radius: 18px;
    overflow: hidden;
}

div[data-testid="stMetric"] {
    background: rgba(15, 23, 42, 0.80);
    border: 1px solid rgba(148, 163, 184, 0.16);
    padding: 16px;
    border-radius: 18px;
}

button[kind="primary"] {
    border-radius: 14px !important;
    font-weight: 800 !important;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPERS
# =========================================================
@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def preprocess_image(image: Image.Image, input_size: int = 224) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize((input_size, input_size))
    arr = np.asarray(image).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    return arr


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - np.max(x)
    exp = np.exp(x)
    return exp / np.sum(exp)


def normalize_output(raw_output: np.ndarray) -> np.ndarray:
    values = np.asarray(raw_output).squeeze().astype(np.float32)
    if values.ndim != 1:
        values = values.reshape(-1)
    total = float(np.sum(values))
    if np.all(values >= 0) and 0.98 <= total <= 1.02:
        return values / total
    return softmax(values)


def predict(image: Image.Image):
    session = load_model()
    input_name = session.get_inputs()[0].name
    arr = preprocess_image(image, INPUT_SIZE)
    outputs = session.run(None, {input_name: arr})
    probs = normalize_output(outputs[0])
    idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[idx]
    confidence = float(probs[idx] * 100)
    return pred_class, confidence, probs


def confidence_status(confidence: float):
    if confidence >= 85:
        return "High Confidence", "#22c55e", "Prediksi sangat kuat"
    if confidence >= 60:
        return "Moderate Confidence", "#f59e0b", "Prediksi cukup kuat"
    return "Low Confidence", "#ef4444", "Prediksi perlu diperiksa ulang"


def severity_style(class_name: str):
    sev = CLASS_DETAILS[class_name]["severity"]
    if sev == "High":
        return "#ef4444", "High Risk"
    if sev == "Medium":
        return "#f59e0b", "Medium Risk"
    return "#22c55e", "Low Risk"


def make_gauge(value: float, title: str = "Confidence"):
    status, color, _ = confidence_status(value)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
        title={"text": title, "font": {"size": 16, "color": "#cbd5e1"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
            "bar": {"color": color},
            "bgcolor": "rgba(15, 23, 42, 0.75)",
            "borderwidth": 1,
            "bordercolor": "rgba(148, 163, 184, 0.22)",
            "steps": [
                {"range": [0, 60], "color": "rgba(239, 68, 68, 0.18)"},
                {"range": [60, 85], "color": "rgba(245, 158, 11, 0.18)"},
                {"range": [85, 100], "color": "rgba(34, 197, 94, 0.18)"}
            ],
            "threshold": {
                "line": {"color": "#ffffff", "width": 4},
                "thickness": 0.75,
                "value": value
            }
        }
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=24, r=24, t=44, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc")
    )
    return fig


def make_probability_chart(probs: np.ndarray):
    df = pd.DataFrame({
        "Class": [CLASS_DISPLAY[c] for c in CLASS_NAMES],
        "Probability": [float(x * 100) for x in probs]
    }).sort_values("Probability", ascending=True)

    fig = px.bar(
        df,
        x="Probability",
        y="Class",
        orientation="h",
        text=df["Probability"].map(lambda x: f"{x:.2f}%"),
        range_x=[0, 100],
        color="Probability",
        color_continuous_scale=["#1e293b", "#38bdf8", "#22c55e"]
    )
    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>"
    )
    fig.update_layout(
        height=360,
        margin=dict(l=8, r=36, t=16, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.22)",
        font=dict(color="#f8fafc"),
        xaxis=dict(title="", gridcolor="rgba(148, 163, 184, 0.12)", ticksuffix="%"),
        yaxis=dict(title=""),
        coloraxis_showscale=False
    )
    return fig


def make_performance_chart(metric: str):
    df = PERF_DF.sort_values(metric, ascending=True)
    fig = px.bar(
        df,
        x=metric,
        y="Class",
        orientation="h",
        text=df[metric].map(lambda x: f"{x:.2f}%"),
        range_x=[0, 100],
        color=metric,
        color_continuous_scale=["#334155", "#38bdf8", "#22c55e"]
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=f"<b>%{{y}}</b><br>{metric}: %{{x:.2f}}%<extra></extra>"
    )
    fig.update_layout(
        height=390,
        margin=dict(l=8, r=40, t=10, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.22)",
        font=dict(color="#f8fafc"),
        xaxis=dict(title="", gridcolor="rgba(148, 163, 184, 0.12)", ticksuffix="%"),
        yaxis=dict(title=""),
        coloraxis_showscale=False
    )
    return fig


def image_to_base64(image: Image.Image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def create_html_report(record, prob_df):
    rows = ""
    for _, row in prob_df.iterrows():
        rows += f"""
        <tr>
            <td>{row['Class']}</td>
            <td>{row['Probability (%)']:.2f}%</td>
        </tr>
        """

    performance_rows = ""
    for _, row in PERF_DF.iterrows():
        performance_rows += f"""
        <tr>
            <td>{row['Class']}</td>
            <td>{row['Precision']:.2f}%</td>
            <td>{row['Recall']:.2f}%</td>
            <td>{row['F1-Score']:.2f}%</td>
            <td>{int(row['Support'])}</td>
        </tr>
        """

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>SolarGuard AI Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 30px; color: #0f172a; }}
            .header {{ background: #0f172a; color: white; padding: 24px; border-radius: 16px; }}
            .card {{ border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px; margin-top: 16px; }}
            table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
            th, td {{ border: 1px solid #e2e8f0; padding: 10px; text-align: left; }}
            th {{ background: #f1f5f9; }}
            .value {{ font-size: 28px; font-weight: bold; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>SolarGuard AI Prediction Report</h1>
            <p>Generated at {record['Timestamp']}</p>
        </div>

        <div class="card">
            <h2>Prediction Result</h2>
            <p>Image: <b>{record['Image Name']}</b></p>
            <p>Prediction: <span class="value">{record['Prediction']}</span></p>
            <p>Confidence: <b>{record['Confidence (%)']:.2f}%</b></p>
            <p>Status: <b>{record['Confidence Status']}</b></p>
            <p>Risk Level: <b>{record['Risk Level']}</b></p>
        </div>

        <div class="card">
            <h2>Recommended Action</h2>
            <p>{record['Recommended Action']}</p>
        </div>

        <div class="card">
            <h2>Probability Distribution</h2>
            <table>
                <tr><th>Class</th><th>Probability</th></tr>
                {rows}
            </table>
        </div>

        <div class="card">
            <h2>Model Performance</h2>
            <p>Overall Accuracy: <b>{MODEL_ACCURACY:.2f}%</b></p>
            <p>Top-1 Validation Accuracy: <b>{TOP1_ACCURACY:.2f}%</b></p>
            <p>Top-5 Validation Accuracy: <b>{TOP5_ACCURACY:.2f}%</b></p>
            <table>
                <tr>
                    <th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th>
                </tr>
                {performance_rows}
            </table>
        </div>
    </body>
    </html>
    """


def kpi_card(label, value, caption):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def show_hero():
    st.markdown(f"""
    <div class="hero">
        <div class="hero-badge">☀️ AI Powered Monitoring Dashboard</div>
        <h1 class="hero-title">SolarGuard AI</h1>
        <div class="hero-subtitle">
            Sistem klasifikasi kondisi panel surya berbasis YOLOv8 dan ONNX Runtime.
            Aplikasi ini membantu membaca kondisi visual panel, menampilkan confidence,
            akurasi model, performa per kelas, dan rekomendasi tindakan.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## ☀️ SolarGuard AI")
    st.caption("Solar Panel Defect Classification")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["Prediction Dashboard", "Model Performance", "Prediction History", "About"],
        index=0
    )

    st.markdown("---")
    st.markdown("### Model Summary")
    st.markdown(f"""
    <div class="info-box">
        <div class="info-title">{MODEL_NAME}</div>
        <div class="info-text">
            Accuracy: <b>{MODEL_ACCURACY:.2f}%</b><br>
            Top-5 Accuracy: <b>{TOP5_ACCURACY:.2f}%</b><br>
            Input: <b>{INPUT_SIZE} x {INPUT_SIZE}</b><br>
            Format: <b>ONNX</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Class Labels")
    for cls in CLASS_NAMES:
        st.markdown(f'<span class="class-chip">{CLASS_DISPLAY[cls]}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Built for Streamlit deployment")


# =========================================================
# PAGE: PREDICTION DASHBOARD
# =========================================================
if page == "Prediction Dashboard":
    show_hero()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Overall Accuracy", f"{MODEL_ACCURACY:.2f}%", "Manual test evaluation")
    with c2:
        kpi_card("Top-5 Accuracy", f"{TOP5_ACCURACY:.2f}%", "Validation result")
    with c3:
        kpi_card("Classes", f"{len(CLASS_NAMES)}", "Panel condition categories")
    with c4:
        kpi_card("Test Images", f"{TEST_IMAGES}", "Evaluation support")

    st.markdown('<div class="section-title">Image Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Upload satu atau beberapa gambar panel surya. Sistem akan membaca kondisi panel dan menampilkan hasil prediksi.</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload solar panel image",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="Gunakan gambar panel surya yang jelas agar hasil klasifikasi lebih stabil."
    )

    if not uploaded_files:
        st.markdown("""
        <div class="card">
            <h3 style="margin-top:0;color:#f8fafc;">Mulai analisis gambar</h3>
            <p style="color:#cbd5e1;">
                Upload gambar panel surya pada area di atas. Setelah gambar masuk,
                dashboard akan menampilkan prediksi, confidence, status keyakinan model,
                grafik probabilitas, rekomendasi tindakan, dan file laporan yang bisa diunduh.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Supported Conditions</div>', unsafe_allow_html=True)
        sx = st.columns(3)
        sample_labels = [
            ("Bird Drop", "Kotoran burung pada panel"),
            ("Clean", "Panel dalam kondisi bersih"),
            ("Dusty", "Debu menutupi permukaan panel"),
            ("Electrical Damage", "Indikasi kerusakan listrik"),
            ("Physical Damage", "Kerusakan fisik panel"),
            ("Snow Covered", "Panel tertutup salju"),
        ]
        for i, (name, desc) in enumerate(sample_labels):
            with sx[i % 3]:
                st.markdown(f"""
                <div class="card">
                    <div class="info-title">{name}</div>
                    <div class="info-text">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

    else:
        for uploaded_file in uploaded_files:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                pred_class, confidence, probs = predict(image)
                status_label, status_color, status_desc = confidence_status(confidence)
                severity_color, risk_level = severity_style(pred_class)
                class_info = CLASS_DETAILS[pred_class]

                prob_df = pd.DataFrame({
                    "Class": [CLASS_DISPLAY[c] for c in CLASS_NAMES],
                    "Probability (%)": [float(p * 100) for p in probs]
                }).sort_values("Probability (%)", ascending=False)

                record = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Image Name": uploaded_file.name,
                    "Prediction": CLASS_DISPLAY[pred_class],
                    "Confidence (%)": round(confidence, 2),
                    "Confidence Status": status_label,
                    "Risk Level": risk_level,
                    "Recommended Action": class_info["action"]
                }

                st.session_state.history.append(record)

                st.markdown(f'<div class="section-title">Result: {uploaded_file.name}</div>', unsafe_allow_html=True)

                left, right = st.columns([1.05, 1], gap="large")

                with left:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.image(image, caption="Uploaded Solar Panel Image", use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with right:
                    st.markdown(f"""
                    <div class="prediction-card">
                        <div class="prediction-label">Prediction Result</div>
                        <div class="prediction-main">{CLASS_DISPLAY[pred_class]}</div>
                        <div class="prediction-confidence">Confidence: {confidence:.2f}%</div>
                        <span class="status-pill" style="background:{status_color};">{status_label}</span>
                        <span class="status-pill" style="background:{severity_color}; margin-left:8px;">{risk_level}</span>
                    </div>
                    """, unsafe_allow_html=True)

                    g1, g2 = st.columns(2)
                    with g1:
                        st.plotly_chart(make_gauge(confidence, "Confidence"), use_container_width=True)
                    with g2:
                        st.plotly_chart(make_gauge(MODEL_ACCURACY, "Model Accuracy"), use_container_width=True)

                st.markdown('<div class="section-title">Probability Distribution</div>', unsafe_allow_html=True)
                st.plotly_chart(make_probability_chart(probs), use_container_width=True)

                rec_col1, rec_col2 = st.columns([1, 1])
                with rec_col1:
                    st.markdown(f"""
                    <div class="info-box">
                        <div class="info-title">Risk Interpretation</div>
                        <div class="info-text">{class_info["risk"]}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with rec_col2:
                    st.markdown(f"""
                    <div class="info-box">
                        <div class="info-title">Recommended Action</div>
                        <div class="info-text">{class_info["action"]}</div>
                    </div>
                    """, unsafe_allow_html=True)

                exp_col1, exp_col2 = st.columns([1, 1])
                with exp_col1:
                    csv_data = prob_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Probability CSV",
                        data=csv_data,
                        file_name=f"probability_{Path(uploaded_file.name).stem}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with exp_col2:
                    report_html = create_html_report(record, prob_df)
                    st.download_button(
                        "Download HTML Report",
                        data=report_html,
                        file_name=f"report_{Path(uploaded_file.name).stem}.html",
                        mime="text/html",
                        use_container_width=True
                    )

                with st.expander("Show probability table"):
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Gagal memproses {uploaded_file.name}: {e}")


# =========================================================
# PAGE: MODEL PERFORMANCE
# =========================================================
elif page == "Model Performance":
    show_hero()

    st.markdown('<div class="section-title">Model Evaluation Summary</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Angka berikut diambil dari notebook pelatihan dan evaluasi model sebelumnya.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Overall Accuracy", f"{MODEL_ACCURACY:.2f}%", "Test set manual evaluation")
    with c2:
        kpi_card("Top-1 Accuracy", f"{TOP1_ACCURACY:.2f}%", "Validation result")
    with c3:
        kpi_card("Top-5 Accuracy", f"{TOP5_ACCURACY:.2f}%", "Validation result")
    with c4:
        kpi_card("Dataset Split", f"{TRAIN_IMAGES}/{VAL_IMAGES}/{TEST_IMAGES}", "Train, val, test")

    metric = st.selectbox(
        "Choose performance metric",
        ["Precision", "Recall", "F1-Score"],
        index=0
    )

    st.markdown(f'<div class="section-title">{metric} by Class</div>', unsafe_allow_html=True)
    st.plotly_chart(make_performance_chart(metric), use_container_width=True)

    st.markdown('<div class="section-title">Performance Table</div>', unsafe_allow_html=True)
    st.dataframe(PERF_DF, use_container_width=True, hide_index=True)

    perf_csv = PERF_DF.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Model Performance CSV",
        data=perf_csv,
        file_name="model_performance_solarguard_ai.csv",
        mime="text/csv"
    )

    st.markdown("""
    <div class="info-box">
        <div class="info-title">Evaluation Note</div>
        <div class="info-text">
            Overall accuracy sebesar 90.23% berasal dari evaluasi manual pada test set berisi 133 gambar.
            Nilai top-1 accuracy sebesar 90.20% dan top-5 accuracy sebesar 99.20% berasal dari validasi YOLOv8.
            Kelas Physical Damage memiliki nilai precision terendah, sehingga hasil untuk kelas ini perlu dibaca lebih hati-hati.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# PAGE: PREDICTION HISTORY
# =========================================================
elif page == "Prediction History":
    show_hero()
    st.markdown('<div class="section-title">Prediction History</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Riwayat ini tersimpan selama sesi aplikasi masih aktif.</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("Belum ada riwayat prediksi. Upload gambar pada halaman Prediction Dashboard.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

        hist_csv = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction History CSV",
            data=hist_csv,
            file_name="prediction_history_solarguard_ai.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()


# =========================================================
# PAGE: ABOUT
# =========================================================
else:
    show_hero()

    st.markdown('<div class="section-title">About This Application</div>', unsafe_allow_html=True)

    a1, a2 = st.columns([1, 1], gap="large")

    with a1:
        st.markdown(f"""
        <div class="card">
            <h3 style="color:#f8fafc;margin-top:0;">System Information</h3>
            <div class="info-text">
                Model: <b>{MODEL_NAME}</b><br>
                Deployment: <b>{DEPLOYMENT_FORMAT}</b><br>
                Input Size: <b>{INPUT_SIZE} x {INPUT_SIZE}</b><br>
                Classes: <b>{len(CLASS_NAMES)}</b><br>
                Overall Accuracy: <b>{MODEL_ACCURACY:.2f}%</b><br>
                Top-5 Accuracy: <b>{TOP5_ACCURACY:.2f}%</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with a2:
        st.markdown("""
        <div class="card">
            <h3 style="color:#f8fafc;margin-top:0;">Best Use</h3>
            <div class="info-text">
                Gunakan aplikasi ini sebagai alat bantu klasifikasi visual kondisi panel surya.
                Hasil prediksi tidak menggantikan pemeriksaan teknis lapangan.
                Untuk kategori Electrical Damage dan Physical Damage, tetap perlukan inspeksi teknisi.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Class Definitions</div>', unsafe_allow_html=True)

    for cls in CLASS_NAMES:
        color, risk = severity_style(cls)
        detail = CLASS_DETAILS[cls]
        st.markdown(f"""
        <div class="info-box">
            <div class="info-title">{CLASS_DISPLAY[cls]} <span style="color:{color};">({risk})</span></div>
            <div class="info-text">
                {detail["risk"]}<br>
                <b>Recommended action:</b> {detail["action"]}
            </div>
        </div>
        <br>
        """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    SolarGuard AI • YOLOv8 Classification • ONNX Runtime • Streamlit Dashboard
</div>
""", unsafe_allow_html=True)
