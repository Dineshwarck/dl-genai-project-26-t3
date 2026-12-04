import io
import os
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, predictor
from app.predictor import mask_to_rle, post_process_mask

def make_dummy_jpg_bytes(width: int = 800, height: int = 128) -> bytes:
    """Create an in-memory JPEG steel strip image for API testing."""
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()

def test_mask_to_rle_empty_and_nonempty():
    empty = np.zeros((128,800), dtype=np.uint8)
    assert mask_to_rle(empty) == ""

    mask = np.zeros((128,800), dtype=np.uint8)
    mask[0:4, 0] = 1 # Column 0, rows 0..3 -> 1-based Fortran index: start 1, len 4
    assert mask_to_rle(mask) == "1 4"

def test_post_process_mask_filters_speckles():
    mask_bin = np.zeros((4, 128, 800), dtype=np.uint8)
    # Channel 0 (defect_a) MIN_AREA is 60:
    # 1) Tiny 3x3 = 9px speckle (should be removed)
    mask_bin[0, 10:13, 10:13] = 1
    # 2) Valid 10x10 = 100px defect (should be kept)
    mask_bin[0, 50:60, 100:110] = 1

    cleaned = post_process_mask(mask_bin)
    assert cleaned[0, 10:13, 10:13].sum() == 0
    assert cleaned[0, 50:60, 100:110].sum() == 100

# --- 2. API Integration Tests ---                
def test_predict_empty_upload_returns_400(monkeypatch):
    monkeypatch.setattr(predictor, "load_models", lambda: None)
    with TestClient(app) as client:
        resp = client.post("/predict", files={"file":("empty.jpg", b"", "image/jpeg")})
        assert resp.status_code == 400

@pytest.mark.skipif(
    not os.path.exists("models/onnx/resattunet_fold0.onnx"),
    reason="ONNX models not present locally",
)

def test_live_onnx_health_and_predict():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["models_loaded"] == 5

        img_bytes = make_dummy_jpg_bytes()
        pred_resp = client.post(
            "/predict?mode=fast&use_tta=false&return_overlay=false",
            files={"file": ("sample.jpg", io.BytesIO(img_bytes), "image/jpeg")},
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["decision"] in ("PASS", "REJECT")
        assert body["mode"] == "fast"
