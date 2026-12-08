import base64
import io
import os
import sys
import threading

import gradio as gr
from PIL import Image

try:
    import spaces
    gpu_decorator = spaces.GPU(duration=30)
except ImportError:
    def gpu_decorator(fn):
        return fn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.fetch_onnx_only import main as fetch_onnx_models
from app.main import predictor

_model_lock = threading.Lock()
_models_ready = False


def ensure_models_loaded():
    global _models_ready
    if _models_ready:
        return
    with _model_lock:
        if not _models_ready:
            fetch_onnx_models()
            predictor.load_models()
            _models_ready = True


@gpu_decorator
def inspect_steel(image: Image.Image, mode: str, use_tta: bool):
    if image is None:
        return None, "Please upload a steel strip image.", {}, [], ""

    ensure_models_loaded()
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    result = predictor.predict(
        image_bytes=buf.getvalue(),
        mode=mode,
        use_tta=use_tta,
        return_overlay=True,
    )

    overlay_img = None
    if result.get("overlay_png_base64"):
        overlay_img = Image.open(io.BytesIO(base64.b64decode(result["overlay_png_base64"])))

    t = result["timings"]
    verdict = (
        f"VERDICT: {result['decision']} | Trace ID: {result['request_id']} | "
        f"{len(result['defects'])} defect(s) | "
        f"Total: {t['total_ms']} ms (Pre: {t['preprocess_ms']}ms, Model: {t['model_ms']}ms, Post: {t['postproc_ms']}ms)"
    )
    table_rows = [
        [d["defect_class"], d["label"], d["confidence"], d["area_px"], str(d["bbox"])]
        for d in result["defects"]
    ]
    return overlay_img, verdict, result["class_probabilities"], table_rows, result["request_id"]


def submit_qa_feedback(request_id: str, operator_verdict: str, notes: str):
    if not request_id:
        return "Run an inspection first before submitting feedback."
    try:
        res = predictor.telemetry.log_feedback(request_id=request_id, operator_verdict=operator_verdict, notes=notes)
        status = "Agreed" if res["agreement"] else "Disagreed (Flagged for Retraining)"
        return f"Saved QA Feedback for {request_id}: Model={res['predicted_decision']}, Operator={res['operator_verdict']} -> {status}"
    except KeyError as e:
        return f"Error: {e}"


def load_monitoring_dashboard():
    s = predictor.telemetry.get_summary()
    status_text = f"Status: {s['drift_status']} | " + " ; ".join(s["drift_alerts"])
    kpis = {
        "total_logged_requests": s["total_logged"],
        "live_defect_rate": f"{s['defect_rate'] * 100:.1f}% (Baseline: {s['baseline_defect_rate'] * 100:.1f}%)",
        "latency_p50_ms": s["p50_ms"],
        "latency_p95_ms": s["p95_ms"],
        "avg_stage_ms": {
            "preprocess": s["avg_preprocess_ms"],
            "onnx_model": s["avg_model_ms"],
            "postproc": s["avg_postproc_ms"],
        },
        "avg_input_brightness": s["avg_brightness"],
        "avg_input_contrast": s["avg_contrast"],
        "borderline_review_queue": s["borderline_count"],
        "qa_feedback_count": s["feedback_count"],
        "qa_agreement_rate": f"{s['qa_agreement_rate'] * 100:.1f}%",
    }
    trace_rows = [
        [r["request_id"], r["mode"], r["decision"], r["total_ms"], r["brightness_mean"], bool(r["is_borderline"])]
        for r in s["recent_traces"]
    ]
    fb_rows = [
        [f["request_id"], f["predicted_decision"], f["operator_verdict"], f["notes"], f["timestamp"]]
        for f in s["recent_feedback"]
    ]
    return status_text, kpis, trace_rows, fb_rows


with gr.Blocks(title="SurfaceGuard AI — Steel Inspection & MLOps") as demo:
    gr.Markdown("# SurfaceGuard AI — Industrial Steel Surface Defect Inspection")
    gr.Markdown("5-Fold ResAttentionUNet + Stage 1 Classifier Consensus (ONNX Runtime) with Live Tracing & Drift Monitoring")

    last_req_id = gr.State(value="")

    with gr.Tabs():
        with gr.Tab("Surface Inspection"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp_img = gr.Image(type="pil", label="Upload Steel Strip Image (.jpg / .png)")
                    mode = gr.Radio(["fast", "audit"], value="fast", label="Inference Mode (fast = Fold 0, audit = 5 Folds)")
                    use_tta = gr.Checkbox(value=False, label="Enable 4-Way TTA (4x slower, higher accuracy)")
                    run_btn = gr.Button("Run Surface Inspection", variant="primary")
                with gr.Column(scale=1):
                    out_img = gr.Image(type="pil", label="Defect Localization Overlay")
                    verdict_box = gr.Textbox(label="Inspection Verdict & Stage Trace")
                    probs_json = gr.JSON(label="Consensus Class Probabilities")

            defects_table = gr.Dataframe(
                headers=["Class", "Type", "Confidence", "Area (px)", "BBox [x1,y1,x2,y2]"],
                label="Detected Defect Regions",
            )

            gr.Markdown("### Human-in-the-Loop QA Feedback (Concept Drift Capture)")
            with gr.Row():
                qa_verdict = gr.Radio(["PASS", "REJECT"], value="PASS", label="True Operator Verdict")
                qa_notes = gr.Textbox(label="QA Notes (optional)", placeholder="e.g., False alarm on roller mark")
                qa_btn = gr.Button("Submit QA Feedback")
            qa_status = gr.Textbox(label="Feedback Status")

            run_btn.click(
                fn=inspect_steel,
                inputs=[inp_img, mode, use_tta],
                outputs=[out_img, verdict_box, probs_json, defects_table, last_req_id],
            )
            qa_btn.click(
                fn=submit_qa_feedback,
                inputs=[last_req_id, qa_verdict, qa_notes],
                outputs=[qa_status],
            )

        with gr.Tab("Observability & Drift"):
            refresh_btn = gr.Button("Refresh Telemetry & Drift", variant="primary")
            drift_banner = gr.Textbox(label="Drift Monitor Status")
            kpi_json = gr.JSON(label="Live System & ML Telemetry")
            traces_df = gr.Dataframe(
                headers=["Trace ID", "Mode", "Decision", "Total (ms)", "Brightness", "Borderline"],
                label="Recent Request Traces",
            )
            feedback_df = gr.Dataframe(
                headers=["Trace ID", "Model", "Operator", "Notes", "Timestamp"],
                label="QA Feedback Log (Retraining Queue)",
            )
            refresh_btn.click(
                fn=load_monitoring_dashboard,
                inputs=[],
                outputs=[drift_banner, kpi_json, traces_df, feedback_df],
            )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )