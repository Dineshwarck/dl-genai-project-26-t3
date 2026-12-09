import base64
import io
import os
import sys
import threading

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from prometheus_client import generate_latest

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


def _decode_b64_image(b64_str: str):
    if not b64_str:
        return None
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


@gpu_decorator
def inspect_steel(image: Image.Image, mode: str, use_tta: bool):
    if image is None:
        return None, None, None, "Please upload a steel strip image.", {}, [], [], ""

    ensure_models_loaded()
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    result = predictor.predict(
        image_bytes=buf.getvalue(),
        mode=mode,
        use_tta=use_tta,
        return_overlay=True,
    )

    raw_overlay = _decode_b64_image(result.get("raw_overlay_png_base64"))
    gated_overlay = _decode_b64_image(result.get("gated_overlay_png_base64"))
    final_overlay = _decode_b64_image(result.get("overlay_png_base64"))

    t = result["timings"]
    verdict = (
        f"VERDICT: {result['decision']} | Request ID: {result['request_id']} | "
        f"OTel Trace: {result['otel_trace_id'][:16]}... | "
        f"{len(result['defects'])} defect(s) | "
        f"Total: {t['total_ms']} ms (Pre: {t['preprocess_ms']}ms, Model: {t['model_ms']}ms, Post: {t['postproc_ms']}ms)"
    )

    meta = result["input_metadata"]
    input_meta_json = {
        "original_resolution": f"{meta['original_height']} x {meta['original_width']} x {meta['original_channels']}ch",
        "model_input_tensor": str(meta["model_input_shape"]),
        "brightness_mean_0_255": meta["brightness_mean"],
        "contrast_std": meta["contrast_std"],
        "sharpness_laplacian_var": meta["sharpness_var"],
    }

    stage_rows = [
        [
            s["defect_class"],
            s["p_clf"] if s["p_clf"] is not None else "-",
            s["p_seg_cls"],
            s["p_consensus"],
            s["gate_threshold"],
            s["gate_multiplier"],
            s["pixel_threshold"],
            s["raw_px"],
            s["gated_px"],
            s["final_px"],
            s["speckles_removed_px"],
        ]
        for s in result["stage_breakdown"]
    ]

    defect_rows = [
        [d["defect_class"], d["label"], d["confidence"], d["area_px"], str(d["bbox"])]
        for d in result["defects"]
    ]
    return (
        raw_overlay,
        gated_overlay,
        final_overlay,
        verdict,
        input_meta_json,
        stage_rows,
        defect_rows,
        result["request_id"],
    )


def submit_qa_feedback(request_id: str, operator_verdict: str, notes: str):
    if not request_id:
        return "Run an inspection first before submitting feedback."
    try:
        res = predictor.telemetry.log_feedback(request_id=request_id, operator_verdict=operator_verdict, notes=notes)
        status = "Agreed" if res["agreement"] else "Disagreed (Flagged for Retraining)"
        return f"Saved QA Feedback for {request_id}: Model={res['predicted_decision']}, Operator={res['operator_verdict']} -> {status}"
    except KeyError as e:
        return f"Error: {e}"


def _build_latency_figure(summary: dict):
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=120)
    stages = ["Preprocess", "ONNX Model", "Post-Proc", "P50 Total", "P95 Total"]
    vals = [
        summary["avg_preprocess_ms"],
        summary["avg_model_ms"],
        summary["avg_postproc_ms"],
        summary["p50_ms"],
        summary["p95_ms"],
    ]
    colors = ["#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#f87171"]
    bars = ax.bar(stages, vals, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("OpenTelemetry Stage Latency & Percentiles")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return fig


def _build_drift_figure(summary: dict):
    traces = list(reversed(summary.get("recent_traces", [])))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4), dpi=120)

    if not traces:
        ax1.text(0.5, 0.5, "No predictions logged yet", ha="center", va="center")
        ax2.text(0.5, 0.5, "No brightness logs yet", ha="center", va="center")
        ax1.set_title("Prediction Drift (Defect Rate)")
        ax2.set_title("Data Drift (Input Brightness)")
        fig.tight_layout()
        return fig

    idxs = list(range(1, len(traces) + 1))
    # Cumulative rolling defect rate across recent requests
    defects = [t["has_defect"] for t in traces]
    rolling_rate = [sum(defects[: i + 1]) / (i + 1) * 100.0 for i in range(len(defects))]
    baseline = summary["baseline_defect_rate"] * 100.0

    ax1.plot(idxs, rolling_rate, marker="o", linewidth=2, color="#2563eb", label="Live Rolling Rate")
    ax1.axhline(baseline, color="#16a34a", linestyle="--", linewidth=1.5, label=f"EDA Baseline ({baseline:.1f}%)")
    ax1.axhspan(max(0, baseline - 20), min(100, baseline + 20), color="#16a34a", alpha=0.1)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Recent Request #")
    ax1.set_ylabel("Defect Rate (%)")
    ax1.set_title("Prediction Drift vs. Training Prior")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.4)

    brightness = [t["brightness_mean"] for t in traces]
    ax2.plot(idxs, brightness, marker="s", linewidth=2, color="#f59e0b", label="Input Brightness")
    ax2.axhline(50, color="#dc2626", linestyle="--", linewidth=1.2, label="Drift Bounds [50, 205]")
    ax2.axhline(205, color="#dc2626", linestyle="--", linewidth=1.2)
    ax2.axhspan(50, 205, color="#16a34a", alpha=0.08)
    ax2.set_ylim(0, 255)
    ax2.set_xlabel("Recent Request #")
    ax2.set_ylabel("Mean Pixel Intensity")
    ax2.set_title("Data Drift (Camera Illumination)")
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    return fig


def load_monitoring_dashboard():
    s = predictor.telemetry.get_summary()
    status_text = (
        f"Drift Status: {s['drift_status']} | "
        f"Logged: {s['total_logged']} | "
        f"Live Defect Rate: {s['defect_rate']*100:.1f}% (Baseline: {s['baseline_defect_rate']*100:.1f}%) | "
        f"Borderline Queue: {s['borderline_count']} | "
        f"QA Agreement: {s['qa_agreement_rate']*100:.1f}% | "
        + " ; ".join(s["drift_alerts"])
    )
    lat_fig = _build_latency_figure(s)
    drift_fig = _build_drift_figure(s)
    prom_text = generate_latest().decode("utf-8")

    trace_rows = [
        [r["request_id"], r["mode"], r["decision"], r["total_ms"], r["brightness_mean"], bool(r["is_borderline"])]
        for r in s["recent_traces"]
    ]
    fb_rows = [
        [f["request_id"], f["predicted_decision"], f["operator_verdict"], f["notes"], f["timestamp"]]
        for f in s["recent_feedback"]
    ]
    return status_text, lat_fig, drift_fig, prom_text, trace_rows, fb_rows


with gr.Blocks(title="SurfaceGuard AI — Steel Inspection & MLOps") as demo:
    gr.Markdown("# SurfaceGuard AI — Industrial Steel Surface Defect Inspection")
    gr.Markdown("5-Fold ResAttentionUNet + Stage 1 Classifier Consensus (ONNX Runtime) | OpenTelemetry & Prometheus Instrumented")

    last_req_id = gr.State(value="")

    with gr.Tabs():
        with gr.Tab("Surface Inspection (4-Stage Pipeline)"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp_img = gr.Image(type="pil", label="Stage 0: Upload Steel Strip Image (.jpg / .png)")
                    mode = gr.Radio(["fast", "audit"], value="fast", label="Inference Mode (fast = Fold 0, audit = 5 Folds)")
                    use_tta = gr.Checkbox(value=False, label="Enable 4-Way TTA (4x slower, higher accuracy)")
                    run_btn = gr.Button("Run 4-Stage Surface Inspection", variant="primary")
                with gr.Column(scale=1):
                    verdict_box = gr.Textbox(label="Stage 4 Verdict & OpenTelemetry Trace")
                    input_meta_box = gr.JSON(label="Stage 1: Input & Preprocessing Metadata")

            gr.Markdown("### Visual Pipeline Progression (Before Gating -> After Soft Gating -> Final Post-Processed)")
            with gr.Row():
                raw_overlay_img = gr.Image(type="pil", label="Stage 2: Raw Segmenter Mask (Before Gating)")
                gated_overlay_img = gr.Image(type="pil", label="Stage 3: Post-Gating Mask (After Soft Quadratic Gate)")
                final_overlay_img = gr.Image(type="pil", label="Stage 4: Final Mask (After Morph Close & Min Area Filter)")

            stage_table = gr.Dataframe(
                headers=[
                    "Class", "P_clf", "P_seg_cls", "P_consensus",
                    "Gate (tau)", "Gate Mult (r^2)", "Px Thresh",
                    "Raw px", "Gated px", "Final px", "Speckles Removed",
                ],
                label="Per-Class Pipeline Breakdown (Explains Gating & Area Filtering)",
            )

            defects_table = gr.Dataframe(
                headers=["Class", "Type", "Confidence", "Final Area (px)", "BBox [x1,y1,x2,y2]"],
                label="Final Detected Defect Regions",
            )

            gr.Markdown("### Human-in-the-Loop QA Feedback (Concept Drift Capture)")
            with gr.Row():
                qa_verdict = gr.Radio(["PASS", "REJECT"], value="PASS", label="True Operator Verdict")
                qa_notes = gr.Textbox(label="QA Notes (optional)", placeholder="e.g., False alarm on diamond mesh pattern")
                qa_btn = gr.Button("Submit QA Feedback")
            qa_status = gr.Textbox(label="Feedback Status")

            run_btn.click(
                fn=inspect_steel,
                inputs=[inp_img, mode, use_tta],
                outputs=[
                    raw_overlay_img,
                    gated_overlay_img,
                    final_overlay_img,
                    verdict_box,
                    input_meta_box,
                    stage_table,
                    defects_table,
                    last_req_id,
                ],
            )
            qa_btn.click(
                fn=submit_qa_feedback,
                inputs=[last_req_id, qa_verdict, qa_notes],
                outputs=[qa_status],
            )

        with gr.Tab("Observability & Drift (OTel + Prometheus)"):
            refresh_btn = gr.Button("Refresh Telemetry & Drift Charts", variant="primary")
            drift_banner = gr.Textbox(label="Drift Monitor Summary")
            with gr.Row():
                latency_plot = gr.Plot(label="Stage Latency & Percentiles")
                drift_plot = gr.Plot(label="Prediction & Data Drift Trends")

            with gr.Accordion("Live Prometheus Scrape Output (/metrics/prometheus)", open=False):
                prom_box = gr.Code(label="Prometheus Metrics Text Format", language="shell")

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
                outputs=[drift_banner, latency_plot, drift_plot, prom_box, traces_df, feedback_df],
            )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
