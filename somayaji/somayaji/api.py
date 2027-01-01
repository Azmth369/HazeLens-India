"""Local development API; deploy behind authenticated, rate-limited infrastructure."""
import base64
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from .agent import estimate_tool, render_tool, layered_tool, MAX_FILE_BYTES
from .layered import LayeredRequest
from .models import EstimateRequest, RenderRequest

app = FastAPI(title="Somayaji | HazeLens India", version="0.6.0")

@app.get("/health")
def health():
    return {"status": "ok", "version": "0.6.0", "stage": "research_prototype"}

@app.post("/v1/estimate")
def estimate(request: EstimateRequest):
    try:
        return estimate_tool(request)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

@app.post("/v1/render")
async def render(request_json: str = Form(...), photo: UploadFile = File(...), depth_npy: UploadFile = File(...)):
    try:
        request = RenderRequest.model_validate_json(request_json)
        a = await photo.read(MAX_FILE_BYTES+1)
        b = await depth_npy.read(MAX_FILE_BYTES+1)
        image, report = await run_in_threadpool(render_tool, request, a, b)
        return {"image_png_base64": base64.b64encode(image).decode("ascii"), "report": report}
    except (ValueError, OSError, EOFError) as exc:
        raise HTTPException(422, str(exc)) from exc

@app.post("/v1/render-layered")
async def layered(request_json: str = Form(...), photo: UploadFile = File(...), depth_npy: UploadFile = File(...)):
    try:
        request = LayeredRequest.model_validate_json(request_json)
        a = await photo.read(MAX_FILE_BYTES+1)
        b = await depth_npy.read(MAX_FILE_BYTES+1)
        image, report = await run_in_threadpool(layered_tool, request, a, b)
        return {"image_png_base64": base64.b64encode(image).decode("ascii"), "report":report}
    except (ValueError,OSError,EOFError) as exc:
        raise HTTPException(422,str(exc)) from exc
