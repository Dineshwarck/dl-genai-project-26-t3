import base64
import os
import time
import uuid
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from app.monitoring import TelemetryStore
from app.otel_prom import (
    BORDERLINE_QUEUE_COUNT,
    INPUT_BRIGHTNESS_MEAN,
    LIVE_DEFECT_RATE,
    REQUESTS_TOTAL,
    STAGE_LATENCY_SECONDS,
    tracer,
)

from app.config import(
    CLASS_THRESHOLDS,
    CLS_GATES,
    DEFECT_CLASSES,
    DEFECT_COLORS_BGR,
    DEFECT_LABELS,
    IMG_HEIGHT,
    IMG_WIDTH,
    MAX_AREAS,
    MIN_AREAS,
    NUM_FOLDS,
    ONNX_DIR,
)

#  Prevent OpenCV multi-thread heap fragmentation in long-running servers
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

def mask_to_rle(mask: np.ndarray) -> str:
    """Encode a 2D binary mask (128, 800) into 1-based Fortran-order RLE."""
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def post_process_mask(mask_bin: np.ndarray) -> np.ndarray:
    """Apply morphological closing and connected-component area filtering"""
    cleaned = np.zeros_like(mask_bin, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for c in range(4):
        ch_mask = mask_bin[c].astype(np.uint8)
        if ch_mask.sum() == 0:
            continue

        ch_mask = cv2.morphologyEx(ch_mask, cv2.MORPH_CLOSE, kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ch_mask, connectivity=8)

        min_area = MIN_AREAS[c]
        max_area = MAX_AREAS[c]
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                cleaned[c][labels == label_id] = 1

    return cleaned

class SurfaceGuardPredictor:
    """Production ONNX inference engine for 5-fold ResAttnetionUNet + Stage 1 Classifier."""

    def __init__(self, onnx_dir: str = ONNX_DIR, telemetry: Optional[TelemetryStore] = None):
        self.onnx_dir = onnx_dir
        self.fold_sessions: List[ort.InferenceSession] = []
        self.classifier_session: Optional[ort.InferenceSession] = None
        self.telemetry = telemetry or TelemetryStore()

        # Monitoring counters
        self.total_requests = 0
        self.total_defective = 0
        self.total_inference_ms = 0.0

    def load_models(self) -> None:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.fold_sessions = []
        for fold in range(NUM_FOLDS):
            path = os.path.join(self.onnx_dir, f"resattunet_fold{fold}.onnx")
            if os.path.exists(path):
                self.fold_sessions.append(
                    ort.InferenceSession(path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
                )

        if not self.fold_sessions:
            raise FileNotFoundError(f"No ResAttentionUNet ONNX models found in {self.onnx_dir}")
        clf_path = os.path.join(self.onnx_dir, "classifier.onnx")
        if os.path.exists(clf_path):
            self.classifier_session = ort.InferenceSession(
                clf_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
            ) 
        # Warmup pass so the first live HTTP request has zero cold-start lag
        dummy = np.zeros((1, 3, IMG_HEIGHT, IMG_WIDTH),dtype=np.float32)
        self.fold_sessions[0].run(None, {"image": dummy})
        if self.classifier_session is not None:
            self.classifier_session.run(None, {"image": dummy})

    def preprocess(self, image_bytes: bytes) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid image file: could not decode image bytes.")

        orig_h, orig_w = bgr.shape[:2]
        orig_c = bgr.shape[2] if bgr.ndim == 3 else 1

        bgr_resized = cv2.resize(bgr, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)
        img_stats = {
            "original_height": int(orig_h),
            "original_width": int(orig_w),
            "original_channels": int(orig_c),
            "model_input_shape": [1, 3, IMG_HEIGHT, IMG_WIDTH],
            "brightness_mean": round(float(gray.mean()), 2),
            "contrast_std": round(float(gray.std()), 2),
            "sharpness_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        }
        rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        return tensor, bgr_resized, img_stats

    def _run_tta_passes(self, session: ort.InferenceSession, x: np.ndarray, use_tta: bool) -> Tuple[np.ndarray, np.ndarray]:
        if not use_tta:
            mask_logits, cls_logits = session.run(None, {"image" : x})
            return sigmoid(mask_logits[0]), sigmoid(cls_logits[0])

        # 4-way TTA: Original, H-Flip, V-Flip, HV-Flip
        x_h = x[:, :, :, ::-1].copy()
        x_v = x[:, :, ::-1, :].copy()
        x_hv = x[:, :, ::-1, ::-1].copy()

        m1, c1 = session.run(None, {"image":x})
        m2, c2 = session.run(None, {"image": x_h})
        m3, c3 = session.run(None, {"image": x_v})
        m4, c4 = session.run(None, {"image": x_hv})

        p_mask = 0.25 * (
            sigmoid(m1[0])
            + sigmoid(m2[0])[:, :, ::-1]
            + sigmoid(m3[0])[:, ::-1, :]
            + sigmoid(m4[0])[:, ::-1, ::-1]
        )
        p_cls = 0.25 * (sigmoid(c1[0]) + sigmoid(c2[0]) + sigmoid(c3[0]) + sigmoid(c4[0]))
        return p_mask, p_cls

    def _build_overlay(self, bgr_img: np.ndarray, cleaned_mask: np.ndarray) -> str:
        overlay = bgr_img.copy()
        for c in range(4):
            ch = cleaned_mask[c] > 0
            if ch.any():
                color = np.array(DEFECT_COLORS_BGR[c], dtype=np.uint8)
                overlay[ch] = (0.55 * overlay[ch] + 0.45 * color).astype(np.uint8)

        ok, buf = cv2.imencode(".png", overlay)
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def predict(self, image_bytes: bytes, mode: str = "fast", use_tta: bool = False, return_overlay: bool = True) -> dict:
        request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()

        with tracer.start_as_current_span("surfaceguard.predict") as root_span:
            span_ctx = root_span.get_span_context()
            otel_trace_id = format(span_ctx.trace_id, "032x") if span_ctx and span_ctx.trace_id else request_id
            root_span.set_attribute("request.id", request_id)
            root_span.set_attribute("inference.mode", mode)
            root_span.set_attribute("inference.use_tta", use_tta)

            # Stage 1: Preprocess + Input Profiling
            with tracer.start_as_current_span("surfaceguard.preprocess") as s_pre:
                x, bgr_img, img_stats = self.preprocess(image_bytes)
                s_pre.set_attribute("image.brightness_mean", img_stats["brightness_mean"])
                s_pre.set_attribute("image.contrast_std", img_stats["contrast_std"])
            t_pre = time.perf_counter()

            # Stage 2: ONNX Model Inference
            with tracer.start_as_current_span("surfaceguard.onnx_inference") as s_mod:
                active_sessions = self.fold_sessions[:1] if mode == "fast" else self.fold_sessions
                s_mod.set_attribute("onnx.folds_used", len(active_sessions))

                mask_prob_sum = np.zeros((4, IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
                seg_cls_sum = np.zeros((4,), dtype=np.float32)

                for sess in active_sessions:
                    p_mask, p_cls = self._run_tta_passes(sess, x, use_tta=use_tta)
                    mask_prob_sum += p_mask
                    seg_cls_sum += p_cls

                mean_mask_probs = mask_prob_sum / len(active_sessions)
                mean_seg_cls = seg_cls_sum / len(active_sessions)

                clf_probs: Optional[np.ndarray] = None
                if self.classifier_session is not None:
                    (clf_logits,) = self.classifier_session.run(None, {"image": x})
                    clf_probs = sigmoid(clf_logits[0])
                    consensus_cls = 0.5 * clf_probs + 0.5 * mean_seg_cls
                else:
                    consensus_cls = mean_seg_cls
            t_model = time.perf_counter()

            # Stage 3 & 4: Soft Quadratic Gating + Post-Processing + Overlays
            with tracer.start_as_current_span("surfaceguard.postprocess"):
                thresholds = np.array([CLASS_THRESHOLDS[c] for c in range(4)], dtype=np.float32)[:, None, None]
                raw_bin = (mean_mask_probs > thresholds).astype(np.uint8)

                gates = np.array([CLS_GATES[c] for c in range(4)], dtype=np.float32)
                ratio = np.clip(consensus_cls / (gates + 1e-7), 0.0, 1.0)
                gate_multipliers = ratio ** 2
                gated_probs = mean_mask_probs * gate_multipliers[:, None, None]

                gated_bin = (gated_probs > thresholds).astype(np.uint8)
                cleaned_mask = post_process_mask(gated_bin)

                stage_breakdown: List[dict] = []
                defects: List[dict] = []
                total_area_px = 0

                for c, class_name in enumerate(DEFECT_CLASSES):
                    raw_px = int(raw_bin[c].sum())
                    gated_px = int(gated_bin[c].sum())
                    final_px = int(cleaned_mask[c].sum())
                    total_area_px += final_px

                    stage_breakdown.append({
                        "defect_class": class_name,
                        "label": DEFECT_LABELS[class_name],
                        "p_clf": round(float(clf_probs[c]), 4) if clf_probs is not None else None,
                        "p_seg_cls": round(float(mean_seg_cls[c]), 4),
                        "p_consensus": round(float(consensus_cls[c]), 4),
                        "gate_threshold": float(CLS_GATES[c]),
                        "gate_multiplier": round(float(gate_multipliers[c]), 4),
                        "pixel_threshold": float(CLASS_THRESHOLDS[c]),
                        "raw_px": raw_px,
                        "gated_px": gated_px,
                        "final_px": final_px,
                        "speckles_removed_px": max(0, gated_px - final_px),
                    })

                    if final_px > 0:
                        ys, xs = np.where(cleaned_mask[c] > 0)
                        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                        defects.append({
                            "defect_class": class_name,
                            "label": DEFECT_LABELS[class_name],
                            "confidence": round(float(consensus_cls[c]), 4),
                            "area_px": final_px,
                            "bbox": bbox,
                            "rle_mask": mask_to_rle(cleaned_mask[c]),
                        })

                raw_overlay_b64 = self._build_overlay(bgr_img, raw_bin) if return_overlay else None
                gated_overlay_b64 = self._build_overlay(bgr_img, gated_bin) if return_overlay else None
                overlay_b64 = self._build_overlay(bgr_img, cleaned_mask) if return_overlay else None
            t_post = time.perf_counter()

            preprocess_ms = round((t_pre - t0) * 1000.0, 2)
            model_ms = round((t_model - t_pre) * 1000.0, 2)
            postproc_ms = round((t_post - t_model) * 1000.0, 2)
            total_ms = round((t_post - t0) * 1000.0, 2)

            has_defect = len(defects) > 0
            decision = "REJECT" if has_defect else "PASS"
            is_borderline = any(0.20 <= float(consensus_cls[c]) <= 0.45 for c in range(4))

            root_span.set_attribute("prediction.decision", decision)
            root_span.set_attribute("prediction.total_area_px", total_area_px)

            self.total_requests += 1
            if has_defect:
                self.total_defective += 1
            self.total_inference_ms += total_ms

            self.telemetry.log_prediction({
                "request_id": request_id,
                "mode": mode,
                "use_tta": use_tta,
                "preprocess_ms": preprocess_ms,
                "model_ms": model_ms,
                "postproc_ms": postproc_ms,
                "total_ms": total_ms,
                "brightness_mean": img_stats["brightness_mean"],
                "contrast_std": img_stats["contrast_std"],
                "sharpness_var": img_stats["sharpness_var"],
                "decision": decision,
                "has_defect": has_defect,
                "prob_a": round(float(consensus_cls[0]), 4),
                "prob_b": round(float(consensus_cls[1]), 4),
                "prob_c": round(float(consensus_cls[2]), 4),
                "prob_d": round(float(consensus_cls[3]), 4),
                "total_area_px": total_area_px,
                "is_borderline": is_borderline,
            })

            # Update Prometheus metrics
            REQUESTS_TOTAL.labels(mode=mode, decision=decision).inc()
            STAGE_LATENCY_SECONDS.labels(stage="preprocess").observe(preprocess_ms / 1000.0)
            STAGE_LATENCY_SECONDS.labels(stage="onnx_inference").observe(model_ms / 1000.0)
            STAGE_LATENCY_SECONDS.labels(stage="postprocess").observe(postproc_ms / 1000.0)
            STAGE_LATENCY_SECONDS.labels(stage="total").observe(total_ms / 1000.0)
            INPUT_BRIGHTNESS_MEAN.set(img_stats["brightness_mean"])
            LIVE_DEFECT_RATE.set(round(self.total_defective / self.total_requests, 4))
            BORDERLINE_QUEUE_COUNT.set(self.telemetry.get_summary().get("borderline_count", 0))

        return {
            "request_id": request_id,
            "otel_trace_id": otel_trace_id,
            "mode": mode,
            "use_tta": use_tta,
            "decision": decision,
            "has_defect": has_defect,
            "inference_ms": total_ms,
            "timings": {
                "preprocess_ms": preprocess_ms,
                "model_ms": model_ms,
                "postproc_ms": postproc_ms,
                "total_ms": total_ms,
            },
            "input_metadata": img_stats,
            "stage_breakdown": stage_breakdown,
            "class_probabilities": {DEFECT_CLASSES[c]: round(float(consensus_cls[c]), 4) for c in range(4)},
            "defects": defects,
            "raw_overlay_png_base64": raw_overlay_b64,
            "gated_overlay_png_base64": gated_overlay_b64,
            "overlay_png_base64": overlay_b64,
        }