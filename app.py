import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="AI vs Real Face Detector",
    page_icon="🙂",
    layout="centered"
)

# ============================================================
# CLEAN LIGHT UI — matching the reference design
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ---- Page background ---- */
.stApp {
    background-color: #eef0f5;
}

/* Hide Streamlit chrome */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* ---- Hero icon ---- */
.hero-icon {
    display: flex;
    justify-content: center;
    margin-bottom: 10px;
}
.hero-icon svg {
    width: 64px;
    height: 64px;
}

/* ---- Title ---- */
.hero-title {
    text-align: center;
    font-size: 34px;
    font-weight: 800;
    color: #3b3fa6;
    margin-bottom: 6px;
    line-height: 1.2;
}

/* ---- Subtitle ---- */
.hero-sub {
    text-align: center;
    font-size: 15px;
    color: #7a7f9a;
    margin-bottom: 28px;
    font-weight: 400;
}

/* ---- White card ---- */
.detector-card {
    background: #ffffff;
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.07);
    margin-bottom: 24px;
}

/* ---- Upload box inside card ---- */
.upload-area {
    border: 2px dashed #c8cde0;
    border-radius: 14px;
    padding: 48px 20px;
    text-align: center;
    color: #a0a8c0;
    font-size: 14px;
    cursor: pointer;
    transition: border-color 0.2s;
}
.upload-area:hover {
    border-color: #6366f1;
}

/* ---- Primary button ---- */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #5b5fcf, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 12px 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: opacity 0.2s !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    opacity: 0.9 !important;
}

/* ---- Secondary button ---- */
.stButton > button[kind="secondary"] {
    background: #f1f3f8 !important;
    color: #4a4f6e !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    padding: 12px 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: background 0.2s !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #e4e7f1 !important;
}

/* ---- Result badge ---- */
.badge-real {
    display: inline-block;
    background: linear-gradient(135deg, #10b981, #059669);
    color: white;
    padding: 8px 24px;
    border-radius: 50px;
    font-size: 16px;
    font-weight: 700;
    box-shadow: 0 4px 14px rgba(16,185,129,0.35);
}
.badge-ai {
    display: inline-block;
    background: linear-gradient(135deg, #ef4444, #dc2626);
    color: white;
    padding: 8px 24px;
    border-radius: 50px;
    font-size: 16px;
    font-weight: 700;
    box-shadow: 0 4px 14px rgba(239,68,68,0.35);
}

/* ---- Confidence bar label ---- */
.conf-label {
    font-size: 13px;
    font-weight: 600;
    color: #64748b;
    margin-bottom: 4px;
}

/* Streamlit file uploader tweaks */
[data-testid="stFileUploader"] {
    background: transparent !important;
}
[data-testid="stFileUploader"] label {
    display: none !important;
}
[data-testid="stFileUploader"] section {
    border: 2px dashed #c8cde0 !important;
    border-radius: 14px !important;
    background: #f8f9fc !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: #6366f1 !important;
}

/* Remove default spinner color clashing */
.stSpinner > div { border-top-color: #6366f1 !important; }

/* Force text colors on light bg */
p, span, label, div { color: #2d3249; }
[data-testid="stWidgetLabel"] p { color: #2d3249 !important; }

/* Progress bar */
[data-testid="stProgressBar"] > div { background-color: #6366f1 !important; }

/* Remove padding top on centered layout */
.block-container { padding-top: 2.5rem !important; }

</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")

model = load_model()
IMG_SIZE = 224

def preprocess(img):
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)

# ============================================================
# SESSION STATE
# ============================================================
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "image_result" not in st.session_state:
    st.session_state.image_result = None
if "confidence" not in st.session_state:
    st.session_state.confidence = None

# ============================================================
# HERO HEADER
# ============================================================
st.markdown("""
<div class="hero-icon">
  <svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
    <circle cx="40" cy="40" r="38" stroke="#5b5fcf" stroke-width="2.5" fill="white"/>
    <!-- dashed inner circle -->
    <circle cx="40" cy="40" r="28" stroke="#8b8fd6" stroke-width="1.5" stroke-dasharray="4 3" fill="none"/>
    <!-- eyes -->
    <circle cx="30" cy="35" r="3.5" fill="#5b5fcf"/>
    <circle cx="50" cy="35" r="3.5" fill="#5b5fcf"/>
    <!-- smile -->
    <path d="M28 48 Q40 58 52 48" stroke="#5b5fcf" stroke-width="2.5" stroke-linecap="round" fill="none"/>
  </svg>
</div>
<p class="hero-title">AI vs Real Face Detector</p>
<p class="hero-sub">Upload a face image to detect if it's AI-generated or real</p>
""", unsafe_allow_html=True)

# ============================================================
# MAIN CARD
# ============================================================
st.markdown('<div class="detector-card">', unsafe_allow_html=True)

if not st.session_state.analyzed:
    # ---- Upload state ----
    uploaded = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploader",
        label_visibility="collapsed"
    )

    if uploaded:
        st.session_state.uploaded_image = uploaded.read()

    if st.session_state.uploaded_image:
        col_img, col_btns = st.columns([1.2, 1])

        with col_img:
            pil_img = Image.open(
                __import__("io").BytesIO(st.session_state.uploaded_image)
            )
            st.image(pil_img, use_container_width=True)

        with col_btns:
            st.markdown("<div style='height: 100px'></div>", unsafe_allow_html=True)

            if st.button("🔍  Analyze Image", type="primary", key="analyze_btn"):
                with st.spinner("Analyzing..."):
                    pil_img = Image.open(
                        __import__("io").BytesIO(st.session_state.uploaded_image)
                    )
                    arr = preprocess(pil_img)
                    pred = model.predict(arr, verbose=0)[0][0]
                    image_result = "REAL" if pred > 0.5 else "AI GENERATED"
                    confidence = pred if pred > 0.5 else 1 - pred

                    st.session_state.prediction = float(pred)
                    st.session_state.image_result = image_result
                    st.session_state.confidence = float(confidence)
                    st.session_state.analyzed = True
                    st.rerun()

            st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

            if st.button("↺  Try Another Image", type="secondary", key="reset_btn_upload"):
                st.session_state.analyzed = False
                st.session_state.uploaded_image = None
                st.session_state.prediction = None
                st.session_state.image_result = None
                st.session_state.confidence = None
                st.rerun()
    else:
        st.markdown("""
        <div class="upload-area">
            <div style="font-size:36px; margin-bottom:10px;">🖼️</div>
            <div style="font-size:15px; font-weight:600; color:#6b7280; margin-bottom:4px;">
                Drag & drop or click to upload
            </div>
            <div style="font-size:12px; color:#9ca3af;">Supports JPG, PNG, WEBP</div>
        </div>
        """, unsafe_allow_html=True)

else:
    # ---- Result state ----
    import io as _io

    pil_img = Image.open(_io.BytesIO(st.session_state.uploaded_image))
    pred = st.session_state.prediction
    image_result = st.session_state.image_result
    confidence = st.session_state.confidence

    col_img, col_res = st.columns([1.2, 1])

    with col_img:
        st.image(pil_img, use_container_width=True)

    with col_res:
        st.markdown("<div style='height: 30px'></div>", unsafe_allow_html=True)

        # Result badge
        badge_class = "badge-real" if image_result == "REAL" else "badge-ai"
        label_text  = "✅ Real Photo" if image_result == "REAL" else "⚠️ AI Generated"
        st.markdown(
            f'<div style="text-align:center; margin-bottom:16px;">'
            f'<span class="{badge_class}">{label_text}</span></div>',
            unsafe_allow_html=True
        )

        # Confidence
        st.markdown(
            f'<div style="text-align:center; font-size:13px; color:#64748b; margin-bottom:16px;">'
            f'Confidence: <strong style="color:#2d3249;">{confidence*100:.1f}%</strong></div>',
            unsafe_allow_html=True
        )

        # Progress bars
        st.markdown('<div class="conf-label">AI Generated</div>', unsafe_allow_html=True)
        st.progress(float(1 - pred))

        st.markdown('<div class="conf-label" style="margin-top:8px;">Real Photo</div>', unsafe_allow_html=True)
        st.progress(float(pred))

        st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)

        if st.button("↺  Try Another Image", type="secondary", key="reset_btn_result"):
            st.session_state.analyzed = False
            st.session_state.uploaded_image = None
            st.session_state.prediction = None
            st.session_state.image_result = None
            st.session_state.confidence = None
            st.rerun()

st.markdown('</div>', unsafe_allow_html=True)