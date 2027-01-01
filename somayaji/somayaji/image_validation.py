"""Numerical evaluation of aligned, matched photo pairs; excludes invalid pixels."""
import numpy as np
from .render import srgb_to_linear
from .models import InputModel
from typing import Literal
from pydantic import Field

class PairMetadata(InputModel):
    scene_id: str = Field(min_length=1)
    reference_source: str = Field(min_length=1)
    target_source: str = Field(min_length=1)
    alignment_verified: bool
    exposure_and_lighting_comparable: bool
    usage_permission_verified: bool
    dataset_kind: Literal["observed","synthetic"]
    notes: str

def compare_pair(reference, simulated, observed, mask, metadata: PairMetadata):
    if not(metadata.alignment_verified and metadata.exposure_and_lighting_comparable and metadata.usage_permission_verified):
        raise ValueError("Aligned geometry, comparable exposure/lighting, and valid usage permission required.")
    arrays=[np.asarray(x) for x in (reference,simulated,observed)]
    if arrays[0].ndim!=3 or arrays[0].shape[2]!=3 or any(x.dtype!=np.uint8 or x.shape!=arrays[0].shape for x in arrays):
        raise ValueError("Require matching RGB uint8 images.")
    mask=np.asarray(mask)
    if mask.dtype!=bool or mask.shape!=arrays[0].shape[:2] or mask.sum()<4: raise ValueError("Need a boolean evaluation mask with at least four pixels.")
    a,b,c=[srgb_to_linear(x.astype(float)/255) for x in arrays]
    def metrics(pred):
        diff=pred[mask]-c[mask]
        luminance=lambda x:x@np.array([.2126,.7152,.0722])
        rmse=float(np.sqrt(np.mean(diff*diff)))
        obs_contrast=float(np.std(luminance(c)[mask]))
        pred_contrast=float(np.std(luminance(pred)[mask]))
        return {"linear_rgb_mae":float(np.mean(abs(diff))),"linear_rgb_rmse":rmse,
                "contrast_std_absolute_error":abs(pred_contrast-obs_contrast)}
    return {"dataset_kind":metadata.dataset_kind,"metadata":metadata.model_dump(),"pixel_count":int(mask.sum()),"mask_fraction":float(mask.mean()),
            "simulated":metrics(b),"unchanged_reference_baseline":metrics(a),
            "warnings":["Self-reported alignment/lighting/permission checks are not independently verified.",
                        "One photo pair is not scientific validation; evaluate held-out episodes and landmarks." ]}
