import joblib
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

# ==================================================
# 1. DEFINISI FUNGSI PREPROCESSING KUSTOM (Sesuai dengan Pipeline)
# ==================================================


def preprocessing_pipeline_ml(df_ml):
    df_ml = df_ml.copy()

    # Kamus bersih tanpa kata 'fumiture'
    package_map = {
        "fragile items": 0,
        "documents": 1,
        "electronics": 2,
        "groceries": 3,
        "furniture": 4,
        "cosmetics": 5,
        "pharmacy": 6,
        "automobile parts": 7,
        "clothing": 8,
    }

    if "package_type" in df_ml.columns:
        df_ml["package_type"] = (
            df_ml["package_type"]
            .astype(str)
            .str.strip()  # Menghapus spasi gaib di ujung teks penyebab NaN
            .str.lower()
            .map(package_map)
            .fillna(-1)  # Mengamankan jika ada teks lain yang tidak cocok
            .astype(int)
        )

    delivery_mode_map = {
        "standard": 0,
        "two day": 1,
        "express": 2,
        "same day": 3,
    }

    if "delivery_mode" in df_ml.columns:
        df_ml["delivery_mode"] = (
            df_ml["delivery_mode"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(delivery_mode_map)
            .fillna(-1)
            .astype(int)
        )

    le = LabelEncoder()
    for col in ["region", "weather_condition"]:
        if col in df_ml.columns:
            df_ml[col] = df_ml[col].astype(str).str.strip().str.lower()
            df_ml[col] = le.fit_transform(df_ml[col]).astype(int)

    return df_ml


# ==================================================
# 2. LOAD MODEL (Gunakan cache_resource)
# ==================================================


@st.cache_resource
def load_model():
    return joblib.load("model/machine_learning/RF_model.pkl")


model = load_model()


# ==================================================
# 3. PAGE CONFIG & CUSTOM CSS
# ==================================================

st.set_page_config(
    page_title="Delivery Cost Prediction",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Academic Letterhead CSS ──
st.markdown(
    """
<style>
    /* ─── Import Fonts ─── */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

    /* ─── Global Reset ─── */
    .stApp {
        background-color: #FFFFFF;
        font-family: 'Poppins', sans-serif;
        color: #222222;
    }

    /* Hide default Streamlit decorations for cleaner look */
    header[data-testid="stHeader"] {
        background-color: #FFFFFF;
        border-bottom: none;
    }

    /* ─── Letterhead Header ─── */
    .letterhead {
        text-align: center;
        padding: 2.5rem 1rem 1.8rem 1rem;
        margin-bottom: 0.5rem;
    }

    .letterhead-title {
        font-family: 'Poppins', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #1E3A5F;
        margin: 0;
        letter-spacing: 0.5px;
        line-height: 1.3;
    }

    .letterhead-subtitle {
        font-family: 'Poppins', sans-serif;
        font-size: 0.95rem;
        font-weight: 400;
        color: #6B7280;
        margin-top: 0.6rem;
        line-height: 1.6;
    }

    /* Thin navy horizontal rule — letterhead separator */
    .letterhead-rule {
        border: none;
        height: 2px;
        background-color: #1E3A5F;
        margin: 0 0 2rem 0;
    }

    .letterhead-rule-thin {
        border: none;
        height: 1px;
        background-color: #E5E7EB;
        margin: 1.8rem 0;
    }

    /* ─── Section Headings ─── */
    .section-heading {
        font-family: 'Poppins', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        color: #1E3A5F;
        margin: 0 0 1rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid #E5E7EB;
    }

    /* ─── Card / Container ─── */
    .doc-card {
        background-color: #FAFAFA;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }

    .doc-card-label {
        font-family: 'Poppins', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #6B7280;
        margin-bottom: 0.3rem;
    }

    .doc-card-value {
        font-family: 'Poppins', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #1E3A5F;
        margin: 0;
    }

    /* ─── Result Display ─── */
    .result-container {
        text-align: center;
        padding: 2rem 1.5rem;
        background-color: #FAFAFA;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }

    .result-label {
        font-family: 'Poppins', sans-serif;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #6B7280;
        margin-bottom: 0.5rem;
    }

    .result-value {
        font-family: 'Poppins', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        color: #1E3A5F;
        margin: 0;
        line-height: 1.2;
    }

    /* ─── Summary Row ─── */
    .summary-row {
        display: flex;
        gap: 0.8rem;
        margin-top: 1.2rem;
    }

    .summary-item {
        flex: 1;
        text-align: center;
        padding: 0.8rem 0.5rem;
        background-color: #FAFAFA;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
    }

    .summary-item .s-label {
        font-family: 'Poppins', sans-serif;
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #6B7280;
        margin-bottom: 2px;
    }

    .summary-item .s-value {
        font-family: 'Poppins', sans-serif;
        font-size: 1rem;
        font-weight: 700;
        color: #222222;
    }

    /* ─── Button Styling ─── */
    .stButton > button[kind="primary"] {
        background-color: #1E3A5F !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.65rem 2rem !important;
        font-family: 'Poppins', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        letter-spacing: 0.3px !important;
        box-shadow: 0 1px 3px rgba(30, 58, 95, 0.15) !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #15304F !important;
        box-shadow: 0 2px 6px rgba(30, 58, 95, 0.25) !important;
    }

    /* ─── Input Styling ─── */
    .stSelectbox label,
    .stNumberInput label {
        font-family: 'Poppins', sans-serif !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        color: #000000 !important;
    }

    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        border-radius: 8px !important;
        border: 1px solid #E5E7EB !important;
        background-color: #000000 !important;
        font-family: 'Poppins', sans-serif !important;
    }

    .stSelectbox > div > div:focus-within,
    .stNumberInput > div > div > input:focus {
        border-color: #1E3A5F !important;
        box-shadow: 0 0 0 1px rgba(30, 58, 95, 0.15) !important;
    }

    /* ─── Expander ─── */
    .streamlit-expanderHeader {
        font-family: 'Poppins', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: #1E3A5F !important;
    }

    /* ─── Dataframe / Table ─── */
    .stDataFrame [data-testid="stDataFrameResizable"] {
        border: 1px solid #E5E7EB !important;
        border-radius: 8px !important;
    }

    /* ─── Footer ─── */
    .doc-footer {
        text-align: center;
        padding: 1.5rem 1rem;
        margin-top: 2rem;
        border-top: 1px solid #E5E7EB;
    }

    .doc-footer p {
        font-family: 'Poppins', sans-serif;
        font-size: 0.78rem;
        color: #6B7280;
        margin: 0.15rem 0;
        line-height: 1.5;
    }

    /* ─── Sidebar (if expanded) ─── */
    section[data-testid="stSidebar"] {
        background-color: #FAFAFA;
        border-right: 1px solid #E5E7EB;
    }

    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        font-family: 'Poppins', sans-serif !important;
        color: #1E3A5F !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==================================================
# 4. LETTERHEAD HEADER
# ==================================================

st.markdown(
    """
<div class="letterhead">
    <p class="letterhead-title">Delivery Cost Prediction</p>
    <p class="letterhead-subtitle">
        Estimasi Biaya Pengiriman Berbasis Model Random Forest Regressor<br>
        Bootcamp Data Science &mdash; Final Exam Project
    </p>
</div>
<hr class="letterhead-rule">
""",
    unsafe_allow_html=True,
)

# ==================================================
# 5. MODEL INFORMATION
# ==================================================

st.markdown(
    '<p class="section-heading">I. Informasi Model</p>',
    unsafe_allow_html=True,
)

info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.markdown(
        """
    <div class="doc-card">
        <p class="doc-card-label">Algorithm</p>
        <p class="doc-card-value" style="font-size: 1.1rem;">Random Forest</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with info_col2:
    st.markdown(
        """
    <div class="doc-card">
        <p class="doc-card-label">R² Score</p>
        <p class="doc-card-value">0.9999</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

with info_col3:
    st.markdown(
        """
    <div class="doc-card">
        <p class="doc-card-label">MAE / RMSE</p>
        <p class="doc-card-value" style="font-size: 1.1rem;">2.07 / 2.90</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.markdown('<hr class="letterhead-rule-thin">', unsafe_allow_html=True)

# ==================================================
# 6. INPUT PARAMETERS
# ==================================================

st.markdown(
    '<p class="section-heading">II. Parameter Pengiriman</p>',
    unsafe_allow_html=True,
)

col_left, col_right = st.columns(2, gap="large")

with col_left:
    distance_km = st.number_input(
        "Jarak Pengiriman (KM)",
        min_value=0.0,
        max_value=500.0,
        value=50.0,
        step=5.0,
        help="Jarak pengiriman dalam kilometer",
    )

    package_weight_kg = st.number_input(
        "Berat Paket (KG)",
        min_value=0.0,
        max_value=100.0,
        value=1.0,
        step=0.5,
        help="Berat paket dalam kilogram",
    )

    delivery_mode = st.selectbox(
        "Mode Pengiriman",
        ["Standard", "Two Day", "Express", "Same Day"],
        help="Pilih mode pengiriman yang diinginkan",
    )

with col_right:
    package_type = st.selectbox(
        "Jenis Paket",
        [
            "Fragile Items",
            "Documents",
            "Electronics",
            "Groceries",
            "Furniture",
            "Cosmetics",
            "Pharmacy",
            "Automobile Parts",
            "Clothing",
        ],
        help="Pilih jenis paket yang akan dikirim",
    )

    region = st.selectbox(
        "Wilayah",
        ["North", "South", "East", "West", "Central"],
        help="Pilih wilayah pengiriman",
    )

    weather_condition = st.selectbox(
        "Kondisi Cuaca",
        ["Clear", "Rainy", "Foggy", "Stormy", "Hot", "Cold"],
        help="Kondisi cuaca saat pengiriman",
    )

st.markdown('<hr class="letterhead-rule-thin">', unsafe_allow_html=True)

# ==================================================
# 7. INFERENCE / PREDIKSI
# ==================================================

st.markdown(
    '<p class="section-heading">III. Hasil Prediksi</p>',
    unsafe_allow_html=True,
)

col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_clicked = st.button(
        "Hitung Estimasi Biaya",
        type="primary",
        use_container_width=True,
    )

if predict_clicked:
    # Membuat dataframe dengan urutan fitur yang sesuai pipeline latih
    input_df = pd.DataFrame(
        {
            "distance_km": [distance_km],
            "package_weight_kg": [package_weight_kg],
            "package_type": [package_type],
            "weather_condition": [weather_condition],
            "region": [region],
            "delivery_mode": [delivery_mode],
        }
    )

    # Kirim data mentah langsung ke model
    prediction = model.predict(input_df)

    # ── Result Display ──
    st.markdown(
        f"""
    <div class="result-container">
        <p class="result-label">Estimasi Biaya Pengiriman</p>
        <p class="result-value">Rp {prediction[0]:,.2f}</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ── Summary ──
    st.markdown(
        f"""
    <div class="summary-row">
        <div class="summary-item">
            <p class="s-label">Jarak</p>
            <p class="s-value">{distance_km} km</p>
        </div>
        <div class="summary-item">
            <p class="s-label">Berat</p>
            <p class="s-value">{package_weight_kg} kg</p>
        </div>
        <div class="summary-item">
            <p class="s-label">Mode</p>
            <p class="s-value">{delivery_mode}</p>
        </div>
        <div class="summary-item">
            <p class="s-label">Wilayah</p>
            <p class="s-value">{region}</p>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    # ── Expandable Detail ──
    with st.expander("Lihat Detail Data Input"):
        st.dataframe(
            input_df,
            use_container_width=True,
            hide_index=True,
        )

# ==================================================
# 8. FOOTER
# ==================================================

st.markdown(
    """
<div class="doc-footer">
    <p>Delivery Cost Prediction &mdash; Powered by Random Forest Regressor</p>
    <p>Dataset: Delivery Logistics (25,000 records) &bull; R² Score: 0.99996 &bull; MAE: 2.07</p>
    <p style="margin-top: 0.5rem;">Bootcamp Data Science &mdash; Final Exam Project</p>
</div>
""",
    unsafe_allow_html=True,
)