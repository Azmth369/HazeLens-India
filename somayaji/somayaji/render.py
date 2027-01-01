"""Depth-aware, linear-light rendering using a same-view reference."""
import numpy as np

def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x+0.055)/1.055)**2.4)

def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4)-0.055)

def render_rgb(rgb, depth_m, target_beta, baseline_beta, airlight_srgb):
    rgb = np.asarray(rgb)
    depth = np.asarray(depth_m, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.shape[:2] != depth.shape:
        raise ValueError("Provide uint8 RGB image and matching H×W metric depth array.")
    if not np.isfinite(depth).all() or (depth < 0).any():
        raise ValueError("Depth must contain finite, nonnegative distances in metres.")
    if not np.isfinite([target_beta, baseline_beta]).all() or baseline_beta < 0 or target_beta < 0:
        raise ValueError("Extinction must be finite and nonnegative.")
    if target_beta < baseline_beta - 1e-12:
        raise ValueError("Target is clearer than reference. Supply a clearer reference; this prototype cannot recover lost scene detail.")
    air = np.asarray(airlight_srgb, dtype=np.float64)
    if air.shape != (3,) or not np.isfinite(air).all() or (air < 0).any() or (air > 1).any():
        raise ValueError("Airlight must be three sRGB values within 0..1.")
    delta = max(0.0, target_beta - baseline_beta)
    transmission = np.exp(-delta * depth / 1000)
    reference = srgb_to_linear(rgb.astype(np.float64)/255)
    output = reference * transmission[..., None] + srgb_to_linear(air) * (1 - transmission[..., None])
    return np.rint(linear_to_srgb(output)*255).astype(np.uint8)
