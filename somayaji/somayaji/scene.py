"""Calibrate optical path distances using independently measured scene landmarks."""
import numpy as np
from typing import Literal
from pydantic import Field, model_validator
from .models import InputModel, Positive, NonNegative

class Landmark(InputModel):
    name: str = Field(min_length=1)
    x: int = Field(ge=0,strict=True)
    y: int = Field(ge=0,strict=True)
    distance_m: Positive
    distance_source: str = Field(min_length=1)
    split: Literal["fit","check"]

class Intrinsics(InputModel):
    fx_px: Positive
    fy_px: Positive
    cx_px: NonNegative
    cy_px: NonNegative
    source: str = Field(min_length=1)

class DepthCalibration(InputModel):
    depth_kind: Literal["relative_range","metric_range","relative_axial","metric_axial"]
    depth_source: str = Field(min_length=1)
    intrinsics: Intrinsics | None = None
    landmarks: list[Landmark] = Field(min_length=3)
    patch_radius_px: int = Field(default=1,ge=0,le=10)
    sky_depth_m: Positive | None = None
    sky_depth_source: str | None = None
    @model_validator(mode="after")
    def check(self):
        if self.depth_kind.endswith("axial") and self.intrinsics is None: raise ValueError("Axial depth needs calibrated camera intrinsics.")
        if self.sky_depth_m is not None and not self.sky_depth_source: raise ValueError("Sky path distance requires explicit source or assumption.")
        if self.sky_depth_source and self.sky_depth_m is None: raise ValueError("Sky source provided without distance.")
        if len([a for a in self.landmarks if a.split=="fit"])<2 or len([a for a in self.landmarks if a.split=="check"])<1: raise ValueError("Require >=2 fit landmarks and >=1 independent check landmark.")
        if len({a.name for a in self.landmarks}) !=len(self.landmarks): raise ValueError("Landmark names must be unique.")
        if len({(a.x,a.y) for a in self.landmarks}) !=len(self.landmarks): raise ValueError("Landmark coordinates must be unique.")
        return self

def calibrate_depth(raw, config: DepthCalibration, sky_mask=None):
    arr=np.asarray(raw,dtype=np.float64)
    if arr.ndim!=2 or not arr.size or arr.size>12_000_000: raise ValueError("Expected nonempty depth raster H×W <=12 MP.")
    if sky_mask is None:
        sky=np.zeros(arr.shape,dtype=bool)
        if config.sky_depth_m is not None: raise ValueError("Supply a sky mask when setting sky depth.")
    else:
        sky=np.asarray(sky_mask)
        if sky.dtype!=bool or sky.shape!=arr.shape: raise ValueError("Sky mask must be boolean and same shape as depth.")
        if np.any(sky) and config.sky_depth_m is None: raise ValueError("Provide documented sky path assumption for masked sky.")
    if not np.isfinite(arr[~sky]).all() or (arr[~sky]<=0).any(): raise ValueError("Non-sky depth pixels must be positive and finite.")
    if config.depth_kind.endswith("axial"):
        k=config.intrinsics
        if not(0<=k.cx_px<arr.shape[1] and 0<=k.cy_px<arr.shape[0]): raise ValueError("Principal point outside supplied image.")
        yy,xx=np.ogrid[:arr.shape[0],:arr.shape[1]]
        arr=arr*np.sqrt(1+((xx-k.cx_px)/k.fx_px)**2+((yy-k.cy_px)/k.fy_px)**2)
    samples=[]
    patches=[]
    r=config.patch_radius_px
    for a in config.landmarks:
        if a.x>=arr.shape[1] or a.y>=arr.shape[0]: raise ValueError("Landmark lies outside the image.")
        y0,y1=max(0,a.y-r),min(arr.shape[0],a.y+r+1)
        x0,x1=max(0,a.x-r),min(arr.shape[1],a.x+r+1)
        for other,ox0,ox1,oy0,oy1 in patches:
            if a.split!=other.split and x0<ox1 and ox0<x1 and y0<oy1 and oy0<y1: raise ValueError("Fit and check landmark patches overlap.")
        patches.append((a,x0,x1,y0,y1))
        if sky[y0:y1,x0:x1].any(): raise ValueError("Landmark patch overlaps sky.")
        pred=float(np.median(arr[y0:y1,x0:x1]))
        samples.append((a,pred))
    fit=[(a,p) for a,p in samples if a.split=="fit"]
    # Scale-only calibration does not invent depth structure; check errors expose model bias.
    scale=float(np.median([a.distance_m/p for a,p in fit]))
    if not np.isfinite(scale) or scale<=0: raise ValueError("Invalid depth scale.")
    out=arr*scale
    if config.sky_depth_m is not None: out[sky]=config.sky_depth_m
    if not np.isfinite(out).all(): raise ValueError("Calibrated depth is not finite.")
    detail=[{"name":a.name,"split":a.split,"measured_distance_m":a.distance_m,"estimated_distance_m":p*scale,"absolute_error_m":abs(p*scale-a.distance_m),"source":a.distance_source} for a,p in samples]
    check=[x["absolute_error_m"] for x in detail if x["split"]=="check"]
    supported=[a.distance_m for a,p in fit]
    lo,hi=min(supported),max(supported)
    outside=((out<lo)|(out>hi))&~sky
    report={"depth_source":config.depth_source,"depth_kind":config.depth_kind,"metric_scale":scale,"landmarks":detail,
            "heldout_landmark_mae_m":float(np.mean(check)),"fit_distance_range_m":[lo,hi],
            "non_sky_extrapolated_fraction":float(outside.sum()/max(1,(~sky).sum())),
            "sky_fraction":float(sky.mean()),"sky_depth_m":config.sky_depth_m,"sky_depth_source":config.sky_depth_source,
            "warnings":["Scale-only calibration; held-out landmark error is not a guarantee of per-pixel accuracy.",
                        "Distances beyond fitted landmarks are extrapolation and may be inaccurate.",
                        "Sky optical path is an explicit approximation, not geometric sky distance."]}
    return out,report
