from app.schemas import FeedbackRequest, FeedbackResponse, MonitoringSummaryResponse
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.predictor import SurfaceGuardPredictor
from app.schemas import HealthResponse, MetricsResponse, PredictionResponse

predictor = SurfaceGuardPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load_models()
    yield


app = FastAPI(
    title="SurfaceGuard AI — Industrial Steel Defect Inspection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy" if len(predictor.fold_sessions) > 0 else "unhealthy",
        models_loaded=len(predictor.fold_sessions),
        classifier_loaded=predictor.classifier_session is not None,
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    total = predictor.total_requests
    return MetricsResponse(
        total_requests=total,
        total_defective=predictor.total_defective,
        total_clean=total - predictor.total_defective,
        defect_rate=round(predictor.total_defective / total, 4) if total > 0 else 0.0,
        avg_inference_ms=round(predictor.total_inference_ms / total, 2) if total > 0 else 0.0,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    mode: Literal["fast", "audit"] = Query("fast", description="'fast' = Fold 0, 'audit' = 5-Fold ensemble"),
    use_tta: bool = Query(False, description="Enable 4-Way Test-Time Augmentation"),
    return_overlay: bool = Query(True, description="Include base64 PNG defect overlay"),
):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = predictor.predict(
            image_bytes=image_bytes,
            mode=mode,
            use_tta=use_tta,
            return_overlay=return_overlay,
        )
        return PredictionResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/metrics/prometheus")
def prometheus_metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitoring/summary", response_model=MonitoringSummaryResponse)
def monitoring_summary():
    return MonitoringSummaryResponse(**predictor.telemetry.get_summary())


@app.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(payload: FeedbackRequest):
    try:
        res = predictor.telemetry.log_feedback(
            request_id=payload.request_id,
            operator_verdict=payload.operator_verdict,
            notes=payload.notes,
        )
        return FeedbackResponse(**res)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
