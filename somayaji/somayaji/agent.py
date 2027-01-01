"""Structured, deterministic tool orchestration, separate from any website."""
from hashlib import sha256
from io import BytesIO
import numpy as np
from PIL import Image
from .models import EstimateRequest, RenderRequest
from .physics import estimate
from .render import render_rgb
from .layered import LayeredRequest, render_layered

MAX_PIXELS = 12_000_000
MAX_FILE_BYTES = 64_000_000

def estimate_tool(request: EstimateRequest):
    return estimate(request.environment, request.profile)

def load_reference(photo: bytes, depth_npy: bytes, warnings):
    if len(photo) > MAX_FILE_BYTES or len(depth_npy) > MAX_FILE_BYTES:
        raise ValueError("Maximum input file size is 64 MB.")
    with Image.open(BytesIO(photo)) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Image exceeds 12 megapixels.")
        if img.mode != "RGB":
            raise ValueError("Provide an 8-bit RGB reference image.")
        if img.getexif().get(274, 1) != 1:
            raise ValueError("Normalize EXIF orientation before providing aligned image and depth.")
        if img.info.get("icc_profile"):
            warnings.append("Input has an ICC profile; renderer assumes source pixels are already sRGB.")
        rgb = np.array(img)
    # Reject object arrays; check NPY header shape BEFORE allocating from untrusted bytes.
    stream = BytesIO(depth_npy)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("Provide a standard NPY v1/v2 metric depth array.")
    if shape != rgb.shape[:2] or dtype.kind not in "fiu" or dtype.itemsize > 8:
        raise ValueError("Depth NPY must have the exact image H×W shape and numeric dtype.")
    stream.seek(0)
    depth = np.load(stream, allow_pickle=False)
    return rgb, depth

def render_tool(request: RenderRequest, photo: bytes, depth_npy: bytes):
    report=estimate_tool(request)
    rgb,depth=load_reference(photo,depth_npy,report["warnings"])
    output = render_rgb(rgb, depth, report["extinction_km_inv"], request.baseline_extinction_km_inv, request.airlight_srgb)
    report["render"] = {
        "baseline_extinction_km_inv": request.baseline_extinction_km_inv,
        "baseline_source": request.baseline_source,
        "depth_source": request.depth_source,
        "airlight_srgb": request.airlight_srgb,
        "reference_sha256": sha256(photo).hexdigest(),
        "depth_sha256": sha256(depth_npy).hexdigest(),
        "width": rgb.shape[1], "height": rgb.shape[0],
        "minimum_depth_m": float(depth.min()), "maximum_depth_m": float(depth.max()),
    }
    report["warnings"].append("Reference and target illumination/airlight must be comparable; sky depth, camera exposure and absolute depth need external validation.")
    encoded = BytesIO()
    Image.fromarray(output).save(encoded, format="PNG")
    return encoded.getvalue(), report


def layered_tool(request: LayeredRequest, photo: bytes, depth_npy: bytes):
    warnings=[]
    rgb,depth=load_reference(photo,depth_npy,warnings)
    out,report=render_layered(rgb,depth,request)
    report["warnings"].extend(warnings)
    report["render"]={"reference_sha256":sha256(photo).hexdigest(),"depth_sha256":sha256(depth_npy).hexdigest(),"width":rgb.shape[1],"height":rgb.shape[0]}
    buf=BytesIO()
    Image.fromarray(out).save(buf,format="PNG")
    return buf.getvalue(),report
