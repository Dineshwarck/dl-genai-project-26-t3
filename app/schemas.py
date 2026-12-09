from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str
    models_loaded: int
    classifier_loaded: bool

class DefectDetection(BaseModel):
    defect_class: str
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    area_px: int = Field(..., ge=0)
    bbox: List[int] = Field(..., description="[x_min, y_min, x_max, y_max]")
    rle_mask: str

class StageTimings(BaseModel):
    preprocess_ms: float
    model_ms: float
    postproc_ms: float
    total_ms: float


class InputMetadata(BaseModel):
    original_height: int
    original_width: int
    original_channels: int
    model_input_shape: List[int]
    brightness_mean: float
    contrast_std: float
    sharpness_var: float


class ClassStageBreakdown(BaseModel):
    defect_class: str
    label: str
    p_clf: Optional[float] = None
    p_seg_cls: float
    p_consensus: float
    gate_threshold: float
    gate_multiplier: float
    pixel_threshold: float
    raw_px: int
    gated_px: int
    final_px: int
    speckles_removed_px: int


class PredictionResponse(BaseModel):
    request_id: str
    otel_trace_id: str
    mode: str
    use_tta: bool
    decision: str = Field(..., description="'PASS' if no defects detected, else 'REJECT'")
    has_defect: bool
    inference_ms: float
    timings: StageTimings
    input_metadata: InputMetadata
    stage_breakdown: List[ClassStageBreakdown]
    class_probabilities: Dict[str, float]
    defects: List[DefectDetection]
    raw_overlay_png_base64: Optional[str] = None
    gated_overlay_png_base64: Optional[str] = None
    overlay_png_base64: Optional[str] = None

class MetricsResponse(BaseModel):
    total_requests: int
    total_defective: int
    total_clean: int
    defect_rate: float
    avg_inference_ms: float

class FeedbackRequest(BaseModel):
    request_id: str
    operator_verdict: Literal["PASS", "REJECT"]
    notes: Optional[str] = ""

class FeedbackResponse(BaseModel):
    request_id: str
    predicted_decision: str
    operator_verdict: str
    agreement: bool
    timestamp: str

class MonitoringSummaryResponse(BaseModel):
    total_logged: int
    defect_rate: float
    baseline_defect_rate: float
    p50_ms: float
    p95_ms: float
    avg_preprocess_ms: float
    avg_model_ms: float
    avg_postproc_ms: float
    avg_brightness: float
    avg_contrast: float
    borderline_count: int
    feedback_count: int
    qa_agreement_rate: float
    drift_status: str
    drift_alerts: List[str]
    recent_traces: List[Dict[str, Any]]
    recent_feedback: List[Dict[str, Any]]

