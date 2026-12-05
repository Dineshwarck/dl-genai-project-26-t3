import os
import wandb

ENTITY = "dineshwar-developer-indian-institute-of-technology"
PROJECT = "24F2004781-t32026"
ONNX_DIR = os.getenv("ONNX_DIR", "models/onnx")

def main():
    os.makedirs(ONNX_DIR, exist_ok=True)
    expected = [f"resattunet_fold{i}.onnx" for i in range(5)] + ["classifier.onnx"]
    if all(os.path.exists(os.path.join(ONNX_DIR, f)) for f in expected):
        print("[ONNX] All 6 ONNX models already cached.")
        return

    print("[W&B] Downloading surfaceguard-onnx:latest ...")
    api = wandb.Api()
    artifact = api.artifact(f"{ENTITY}/{PROJECT}/surfaceguard-onnx:latest", type="model")
    artifact.download(root=ONNX_DIR)
    print("[OK] Downloaded ONNX models to",ONNX_DIR)

if __name__ == "__main__":
    main()    
