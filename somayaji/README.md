# Somayaji — atmospheric visual simulation agent
**HazeLens India · v0.7.0 research prototype · 2027-01-01**

Somayaji is the independently testable backend component of HazeLens India. This
checkpoint contains a deterministic scientific tool core plus offline environmental
data and calibration modules; not a trained AI model or validated photorealistic predictor.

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

## v0.2: environmental data and empirical calibration tools

Parse saved Open-Meteo/CAMS air-quality and weather hourly JSON responses:
```sh
python -m somayaji.cli snapshot examples/synthetic_air_snapshot.json examples/synthetic_weather_snapshot.json 2026-12-01T00:00Z 28.6 77.2
python -m somayaji.cli calibrate examples/synthetic_calibration_observations.json
```
These files are entirely synthetic fixtures, not Delhi observations.
Snapshot adapter checks timezone, units, exact timestamp, missing values, reported
grid position and physically valid PM mass. It marks provider model data as modeled,
not observed. It does not fetch live APIs or use modeled visibility as validation.

Calibration accepts ground observations with explicit timestamps, stations, source,
fog and precipitation flags and train/holdout groups. Defaults: maximum 30 min
time mismatch and 3 km station offset; these are provisional QC thresholds.
Fit three nonnegative optical efficiencies, keep humidity model fixed, require
distinct episodes/dates, enough observations and identifiable features, report
MAE and bias against separate held-out measured visibility plus a baseline.
Synthetic fitting proves numerical recovery only, not real-scene accuracy.

See docs/environmental_intelligence.md for source strategy and constraints.

## v0.3: scene depth calibration and matched-photo evaluation

```sh
# Optional dependencies and a vetted, locally obtained compatible safetensors model:
python -m pip install -e '.[depth,test]'
python -m somayaji.cli depth-predict photo.png local_model_dir raw.npy
python -m somayaji.cli depth-calibrate examples/depth_calibration.json raw.npy depth.npy depth_report.json
python -m somayaji.cli compare-pair examples/pair_metadata.json clear.png predicted.png observed.png mask.npy
```

Replace the placeholder example landmark coordinates/distances and metadata with
real readings. Optionally provide a documented sky distance and --sky-mask with
a boolean .npy array. Calibrate depth convention and geometry before rendering;
do not use inverse depth as metric path length. Use verified sRGB image pairs,
matched exposure and viewpoint, and a boolean .npy evaluation region.

The local AI adapter has not executed a pretrained model in this environment
(Torch/Transformers and weights unavailable). Tests cover the calibration and
evaluation logic and missing-model handling, using synthetic arrays. No actual
real-world photographs or scientific calibration have been acquired. See
docs/scene_intelligence.md for methodology, restrictions and pilot data sources.

## v0.4: reference dataset intake
```sh
python -m somayaji.cli audit-dataset examples/observed_manifest_empty.json examples
```
The empty manifest is intentional: no verified Indian photo/observation pairs
have been acquired. The intake gate checks file hashes, permission attestations,
fixed viewpoint, station/time matches, and holdout leakage. See docs/dataset_intake.md.

## v0.5: empirical calibration and residual uncertainty
```sh
python -m somayaji.cli evaluate-calibration examples/synthetic_uncertainty_observations.json examples/synthetic_uncertainty_plan.json
```
Fit, interval calibration and held-out evaluation are episode/date-disjoint.
The synthetic fixture tests the algorithm; a finite uncertainty range needs
enough calibration episodes. An observed-data optical gate requires explicit
thresholds and cannot be passed using synthetic data. See docs/empirical_calibration.md.

## v0.6: layered spectral rendering
```sh
python -m somayaji.cli render-layered examples/layered_render.json clear.png depth.npy output.png report.json
```
Optional advanced renderer models multiple line-of-sight layers with sourced or
explicitly hypothetical spectral extinction and airlight. Inputs must cover all
optical path depths. Requires a documented approximately clear reference; no
automatic depth or real weather inference. POST /v1/render-layered is available
on the local research API. See docs/layered_rendering.md and release test files.
No matched Indian dataset or empirical calibration exists yet; v0.4 and v0.5
implement intake/evaluation tools, not acquired reference observations.

## v0.7: published observational optical benchmark
```sh
python -m somayaji.cli optical-benchmark examples/delhi_published_optical_means.json
```
Includes five reported Delhi aerosol optical means with citations. Supports a
direct optical layer in the existing layered renderer rather than always
estimating from PM. Use known wavelength and separate sourced exponents for
spectral extrapolation, or explicitly use gray approximation from reported
coefficients. These are aggregate studies, not matched photo validation or
calibrated Indian PM-to-optics coefficients. See docs/observed_optics_and_data_sources.md.
