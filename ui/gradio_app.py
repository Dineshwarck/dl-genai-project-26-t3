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
        return None, "Please upload a steel strip image.", {}, []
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

    verdict = (
        f"VERDICT: {result['decision']} | "
        f"{len(result['defects'])} defect(s) | "
        f"Latency: {result['inference_ms']} ms"
    )
    table_rows = [
        [d["defect_class"], d["label"], d["confidence"], d["area_px"], str(d["bbox"])]
        for d in result["defects"]
    ]
    return overlay_img, verdict, result["class_probabilities"], table_rows


with gr.Blocks(title="SurfaceGuard AI — Steel Inspection") as demo:
    gr.Markdown("# SurfaceGuard AI — Industrial Steel Surface Defect Inspection")
    gr.Markdown("5-Fold ResAttentionUNet + Stage 1 Classifier Consensus (ONNX Runtime) | API Docs available at `/docs`")

    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="pil", label="Upload Steel Strip Image (.jpg / .png)")
            mode = gr.Radio(["fast", "audit"], value="fast", label="Inference Mode (fast = Fold 0, audit = 5 Folds)")
            use_tta = gr.Checkbox(value=False, label="Enable 4-Way TTA (4x slower, higher accuracy)")
            run_btn = gr.Button("Run Surface Inspection", variant="primary")
        with gr.Column(scale=1):
            out_img = gr.Image(type="pil", label="Defect Localization Overlay")
            verdict_box = gr.Textbox(label="Inspection Verdict")
            probs_json = gr.JSON(label="Consensus Class Probabilities")

    defects_table = gr.Dataframe(
        headers=["Class", "Type", "Confidence", "Area (px)", "BBox [x1,y1,x2,y2]"],
        label="Detected Defect Regions",
    )

    run_btn.click(
        fn=inspect_steel,
        inputs=[inp_img, mode, use_tta],
        outputs=[out_img, verdict_box, probs_json, defects_table],
    )



if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )