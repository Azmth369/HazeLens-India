"""Optional, local-only adapter. Model weights are not downloaded by Somayaji."""
from pathlib import Path
import numpy as np
from PIL import Image

def predict_depth_local(photo: str | Path, model_dir: str | Path):
    path=Path(model_dir)
    if not path.is_dir(): raise ValueError("Supply an existing local pretrained model directory.")
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as exc:
        raise RuntimeError("Optional depth dependencies missing. See README; no downloads attempted.") from exc
    with Image.open(photo) as im:
        if im.width*im.height>12_000_000 or im.getexif().get(274,1)!=1: raise ValueError("Provide a normalized photo <=12 MP.")
        rgb=im.convert("RGB")
    processor=AutoImageProcessor.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    model=AutoModelForDepthEstimation.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,use_safetensors=True)
    model.eval()
    inputs=processor(images=rgb,return_tensors="pt")
    with torch.inference_mode():
        outputs=model(**inputs)
        depth=processor.post_process_depth_estimation(outputs,target_sizes=[(rgb.height,rgb.width)])[0]["predicted_depth"]
    raw=depth.detach().cpu().numpy().astype(np.float32)
    if raw.shape!=(rgb.height,rgb.width) or not np.isfinite(raw).all() or (raw<=0).any(): raise ValueError("Model returned invalid depth raster.")
    return raw
