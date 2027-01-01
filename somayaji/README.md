# Somayaji — atmospheric visual simulation agent
**HazeLens India · v0.1.0 research prototype · 2027-01-01**

Somayaji is the independently testable backend component of HazeLens India. This
checkpoint contains an executable deterministic scientific tool core, not a trained
AI model, live-data pipeline, or validated photorealistic predictor.

## Run locally

Python 3.11+ is required. From this directory:

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -e . httpx
python -m unittest discover -s tests -v
python -m somayaji.cli estimate examples/estimate.json
python -m uvicorn somayaji.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the local OpenAPI interface.
The API is intentionally not publicly deployed and has no authentication yet.

### Render an actual reference image

Prerequisites: sRGB 8-bit RGB reference photograph, its aligned H×W numeric
NumPy .npy array of **metric distances in metres**, a justified baseline
extinction, and same-illumination atmospheric light in normalized sRGB.
See examples/render.json (hypothetical placeholders, not calibrated settings).
Depth estimation and calibration are deliberately external to this release.
Do not use arbitrary grayscale intensity as metric distance.

```sh
python -m somayaji.cli render examples/render.json photo.png depth.npy output.png report.json
```

It refuses to simulate cleaner conditions than the reference because lost details
cannot be accurately recovered without further evidence. A same-geometry, verified
clearer reference is needed. All processing preserves image dimensions and geometry.

### Tool interface

- GET /health: readiness and version.
- POST /v1/estimate: JSON request (examples/estimate.json). Returns optical
  estimates, assumptions, provenance and warnings.
- POST /v1/render: multipart form fields request_json, photo, depth_npy.
  Returns base64 PNG plus structured report with input hashes.
- Python interfaces: estimate_tool(EstimateRequest);
  render_tool(RenderRequest, photo_bytes, depth_npy_bytes).

## What is verifiable

- PM10 includes PM2.5; coarse mass = PM10 − PM2.5. Inconsistent values rejected.
- Distinguishes visibility conventions (5% MOR and 2% contrast).
- Supplied visibility constrains total extinction without counting fog/PM twice.
- PM-only extinction is an uncalibrated proxy; sensitivity limits are not probabilities.
- Fog proxy uses supplied liquid water and effective radius, not RH alone.
- Rendering uses metric depth and linearized sRGB; no global tinted-filter shortcut.
- Wind and temperature are recorded but do not alter static optics directly.
- Invalid and incomplete inputs are rejected; output includes limitations.
- No location-specific coefficients, live observations, inferred depth or image generation.

## Source tree

- somayaji/models.py: strict input contracts
- somayaji/physics.py: optical calculation
- somayaji/render.py: depth-aware transform
- somayaji/agent.py: orchestration, file checks, provenance
- somayaji/api.py, cli.py: development interfaces
- tests/: unit, synthetic numerical rendering and local API checks
- examples/: hypothetical input and generated estimate
- docs/: evidence review, calibration plan and data template

## Next milestone

Collect a fixed-camera daylight timeline with time-matched visibility, meteorology
and pollutant observations. Fit/validate optical parameters on disjoint dates
and compare prediction with actual imagery before any website integration.
