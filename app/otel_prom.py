from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import Counter, Gauge, Histogram

# --- OpenTelemetry Tracer Setup ---
_resource = Resource.create({"service.name": "surfaceguard-ai"})
_provider = TracerProvider(resource=_resource)
if not isinstance(trace.get_tracer_provider(), TracerProvider):
    trace.set_tracer_provider(_provider)

tracer = trace.get_tracer("surfaceguard.predictor")

# --- Prometheus Metrics ---
REQUESTS_TOTAL = Counter(
    "surfaceguard_requests_total",
    "Total number of steel surface inspection requests",
    ["mode", "decision"],
)

STAGE_LATENCY_SECONDS = Histogram(
    "surfaceguard_stage_latency_seconds",
    "Latency per pipeline stage in seconds",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

LIVE_DEFECT_RATE = Gauge(
    "surfaceguard_live_defect_rate",
    "Rolling defect detection rate across recent logged predictions",
)

INPUT_BRIGHTNESS_MEAN = Gauge(
    "surfaceguard_input_brightness_mean",
    "Latest input image mean pixel brightness (0-255)",
)

BORDERLINE_QUEUE_COUNT = Gauge(
    "surfaceguard_borderline_queue_count",
    "Number of recent borderline predictions (0.20 <= prob <= 0.45)",
)
