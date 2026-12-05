import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX_DIR = os.getenv("ONNX_DIR", os.path.join(BASE_DIR, "models", "onnx"))

IMG_HEIGHT = 128
IMG_WIDTH = 800
NUM_FOLDS = 5

DEFECT_CLASSES = ["defect_a","defect_b","defect_c","defect_d"]
DEFECT_LABELS ={
    "defect_a": "Inclusions / Pitting",
    "defect_b": "Edge Cracks / Tears",
    "defect_c": "Crazing / Scaling",
    "defect_d": "Surface Patches",
}

# BGR colors for visual overlay mask (A=Blue, B=Red, C=Green, D=Yellow)
DEFECT_COLORS_BGR ={
    0:(255, 140, 0),
    1:(0, 0, 255),
    2:(0, 200, 0),
    3:(0, 215, 255),
}

# Empirically calibrated thresholds from notebooks/final_notebook.ipynb
CLASS_THRESHOLDS = {0: 0.32, 1: 0.35, 2: 0.30, 3: 0.30}
CLS_GATES = {0: 0.25, 1: 0.20, 2: 0.35, 3: 0.35}
MIN_AREAS = {0: 60, 1: 100, 2: 350, 3: 250}
MAX_AREAS = {0: 25000, 1: 15000, 2: 35000, 3: 35000}
