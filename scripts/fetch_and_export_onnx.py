import os
import sys
import shutil
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
import wandb

# Ensure the project root is on Python's import path so `from src.model ....` works
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import ResAttentionUNet, SurfaceDefectClassifier

# --- Configuration ---
WANDB_ENTITY = "dineshwar-developer-indian-institute-of-technology"
WANDB_PROJECT = "24F2004781-t32026"
NUM_FOLDS = 5
PTH_DIR = os.path.join(PROJECT_ROOT, "models", "pth")
ONNX_DIR = os.path.join(PROJECT_ROOT, "models", "onnx")

def load_env_file(env_path:str) -> None:
  """Load key=value pairs from .env into os.environ if not already set."""
  if not os.path.exists(env_path):
    return
  with open(env_path,"r",encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(),value.strip().strip('"').strip("'"))

def download_wandb_artifact(api: wandb.Api, artifact_name:str, target_path: str) -> str:
    """Download a .pth artifact from W&B if it is not already cached locally."""

    if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
        print(f"[Cache] Using existing checkpoint: {target_path}")
        return target_path

    full_name = f"{WANDB_ENTITY}/{WANDB_PROJECT}/{artifact_name}"
    print(f"[W&B] Downloading {full_name} ...")
    artifact = api.artifact(full_name, type="model")
    dl_dir = artifact.download(root=PTH_DIR)

    pth_files = [f for f in os.listdir(dl_dir) if f.endswith(".pth")]

    if not pth_files:
        raise FileNotFoundError(f"No .pth file found inside artifact {full_name}")

    downloaded_file = os.path.join(dl_dir, pth_files[0])
    if downloaded_file != target_path:
        shutil.copyfile(downloaded_file, target_path)
    print(f"[OK] Saved checkpoint -> {target_path}")
    return target_path

def load_clean_state_dict(ckpt_path: str) -> dict:
    """Load checkpoint and strip 'module.' prefix added by DistributedDataParallel.""" 
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    return {k.replace("module.",""): v for k,v in state.items()}

class ResAttONNXWrapper(nn.Module):
    """ONNX does not trace optional boolean flags well, so we wrap forward(x) with return_cls=True fixed."""
    def __init__(self, model: ResAttentionUNet):
        super().__init__()
        self.model = model
    def forward(self, x:torch.Tensor):
        return self.model(x, return_cls=True)

def export_and_verify_resattunet(fold: int, ckpt_path: str) -> None:
    """Export one ResAttentionUNet fold to ONNX and verify numerical equivalence."""
    model  = ResAttentionUNet(in_channels=3, out_channels=4)
    model.load_state_dict(load_clean_state_dict(ckpt_path), strict=False)
    model.eval()

    wrapper = ResAttONNXWrapper(model).eval()
    onnx_path = os.path.join(ONNX_DIR, f"resattunet_fold{fold}.onnx")
    dummy_input = torch.randn(1, 3, 128, 800, dtype=torch.float32)

    print(f"[ONNX] Exporting Fold {fold} -> {onnx_path} ...")
    torch.onnx.export(
        wrapper,
        dummy_input,
        onnx_path,
        input_names=["image"],
        output_names=["mask_logits", "cls_logits"],
        dynamic_axes={
            "image":{0: "batch"},
            "mask_logits":{0:"batch"},
            "cls_logits":{0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Numerical sanity check: PyTorch output vs ONNX Runtime output
    with torch.no_grad():
        pt_mask, pt_cls = wrapper(dummy_input)
    
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_mask, ort_cls = session.run(None, {"image": dummy_input.numpy()})
    np.testing.assert_allclose(pt_mask.numpy(), ort_mask, rtol=1e-3,atol=1e-3)
    np.testing.assert_allclose(pt_cls.numpy(), ort_cls, rtol=1e-3, atol=1e-3)
    print(f"[Verified] Fold {fold} ONNX matches PyTorch! Size:{os.path.getsize(onnx_path) / 1e6:.2f}MB")

def export_and_verify_classifier(ckpt_path: str) -> None:
    """Export Stage 1 SurfaceDefectClassifier to ONNX and verify numerical equivalence."""
    model = SurfaceDefectClassifier(in_channels=3,num_classes=4)
    model.load_state_dict(load_clean_state_dict(ckpt_path), strict=False)
    model.eval()

    onnx_path = os.path.join(ONNX_DIR, "classifier.onnx")
    dummy_input = torch.randn(1, 3, 128, 800, dtype=torch.float32)

    print(f"[ONNX] Exporting Classifier -> {onnx_path} ...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["image"],
        output_names=["cls_logits"],
        dynamic_axes={"image":{0:"batch"}, "cls_logits":{0: "batch"}},
        opset_version=17,
        dynamo=False,
    )    

    with torch.no_grad():
        pt_cls = model(dummy_input)

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    (ort_cls,) = session.run(None,{"image": dummy_input.numpy()})
    np.testing.assert_allclose(pt_cls.numpy(), ort_cls, rtol=1e-3, atol=1e-3)
    print(f"[Verified] Classifer ONNX matches PyTorch! Size:{os.path.getsize(onnx_path) / 1e6:.2f}MB")

def main():
    os.makedirs(PTH_DIR, exist_ok=True)
    os.makedirs(ONNX_DIR, exist_ok=True)
    load_env_file(os.path.join(PROJECT_ROOT, ".env"))

    api = wandb.Api()

    # 1. Fetch & export all 5 folds of ResAttentionUNet
    for fold in range(NUM_FOLDS):
        ckpt_path = os.path.join(PTH_DIR, f"best_resattunet_fold{fold}.pth")
        download_wandb_artifact(api, f"resattunet-fold{fold}-best:latest",ckpt_path)
        export_and_verify_resattunet(fold, ckpt_path)

    # 2. Fetch & export Stage 1 Classifier
    clf_path = os.path.join(PTH_DIR, "best_classifier.pth")
    download_wandb_artifact(api,"classifier-best:latest", clf_path)
    export_and_verify_classifier(clf_path)

    print("\n All 6 ONNX models exported and verified in models/onnx/!")

if __name__ == "__main__":
    main()    


