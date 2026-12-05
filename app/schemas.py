from typing import Dict, List, Optional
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

class PredictionResponse(BaseModel):
    mode: str
    use_tta: bool
    decision: str = Field(..., description="'PASS' if no defects detected, esle 'REJECT'")
    has_defect: bool
    inference_ms: float
    class_probabilities: Dict[str, float]
    defects: List[DefectDetection]
    overlay_png_base64: Optional[str] = None

class MetricsResponse(BaseModel):
    total_requests: int
    total_defective: int
    total_clean: int
    defect_rate: float
    avg_inference_ms: float