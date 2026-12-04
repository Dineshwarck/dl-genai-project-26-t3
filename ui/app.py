import base64
import os
import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="SurfaceGuard AI - Steel Inspection", layout="wide")
st.title("SurfaceGuard AI - Industrial Steel Surface Defect Inspection")
st.caption("5-fold ResAttentionUNet + Stage 1 Classifier Consensus (ONNX Runtime)")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Inference Settings")
    mode = st.radio(
        "Inference Mode",
        options=["fast", "audit"],
        index=0,
        help="fast = Fold 0 (~0.7s CPU) | audit = All 5 Folds",
    )
    use_tta = st.checkbox("Enable 4-way TTA (4x slower, higher accuracy)", value=False)

    st.divider()
    st.subheader("System Health")
    try:
        h = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"Status: {h['status']} | Folds:{h['models_loaded']} | Clf:{h['classifier_loaded']}")
    except Exception:
        st.error("API offline. Start uvicorn on port 8000.")

    if st.button("Refresh Live Metrics"):
        try:
            m = requests.get(f"{API_URL}/metrics", timeout=3).json()
            st.metric("Total Inspections", m["total_requests"])
            st.metric("Defect Rate", f"{m['defect_rate'] * 100:.1f}%")
            st.metric("Avg Latency", f"{m["avg_inference_ms"]:.1f} ms")

        except Exception:
            st.warning("Could not fetch metrics.")

# --- Main Inspection Panel ---
uploaded_file = st.file_uploader("Upload Steel Strip Image (.jpg / .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Strip Image")
        st.image(Image.open(uploaded_file), use_container_width=True)
    if st.button("Run Surface Inspection", type="primary"):
        with st.spinner(f"Running {mode.upper()} inspection..."):
            uploaded_file.seek(0)
            resp = requests.post(
                f"{API_URL}/predict",
                params={"mode": mode, "use_tta": use_tta, "return_overlay": True},
                files={"file": (uploaded_file.name, uploaded_file.read(), uploaded_file.type)},
                timeout=60,
            )
        if resp.status_code != 200:
            st.error(f"API Error {resp.status_code}: {resp.text}")
        else:
            data = resp.json()

            # Verdict Banner
            if data["has_defect"]:
                st.error(f"VERDICT: {data['decision']} - {len(data['defects'])} defect class(es) detected ({data['inference_ms']} ms)")
            else:
                st.success(f"VERDICT: {data['decision']} - Clean steel surface ({data['inference_ms']} ms)")

            # Overlay Image
            if data.get("overlay_png_base64"):
                with col2:
                    st.subheader("Defect Localization Overlay")
                    overlay_bytes = base64.b64decode(data["overlay_png_base64"])
                    st.image(overlay_bytes, use_container_width=True)

            # Class Probabilities & Detection Table
            st.subheader("Stage-1 + Segmenter Consensus Probabilities")
            prob_cols = st.columns(4)
            for idx, (cls_name, prob) in enumerate(data["class_probabilities"].items()):
                prob_cols[idx].metric(cls_name.upper(), f"{prob * 100:.2f}%")

            if data["defects"]:
                st.subheader("Detected Defect Regions")
                st.dataframe(
                    [
                        {
                            "Class": d["defect_class"],
                            "Type": d["label"],
                            "Confidence": d["confidence"],
                            "Area (px)": d["area_px"],
                            "BBox [x1, y1, x2, y2]": str(d["bbox"]),
                        }
                        for d in data["defects"]
                    ],
                    use_container_width=True,
                )                        

