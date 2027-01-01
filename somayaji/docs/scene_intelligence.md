# v0.3 Scene intelligence and real-image evaluation readiness

Somayaji requires physically relevant *path distance* rather than raw depth-map brightness.
A monocular model can estimate depth but often has scale error, limited far-range
support and issues with sky or severe low contrast. Model outputs alone cannot
be trusted as exact metres. No raw inverse-depth or disparity is accepted as depth;
a separate conversion with documented camera/model convention would be needed.

## Optional model route

Candidate: Depth Anything V2 Metric Outdoor Small, Transformers-compatible:
https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf .
Outdoor metric model is fine-tuned on Virtual KITTI. The model's published small
backbone and metric checkpoints have licensing information that should be reviewed
for the chosen exact artifact before production redistribution:
https://github.com/DepthAnything/Depth-Anything-V2/issues/245 .
A separate metric small checkpoint page explicitly lists Apache-2.0:
https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small .
Do not equate the licenses of all model variants. No third-party model weights are
included in this release. The adapter accepts a vetted local Transformers model
directory with safetensors, local_files_only=True and trust_remote_code=False.
Torch and Transformers are optional, absent in this workspace; no real inference
was executed. Model deployment, speed, depth convention and performance remain
to be tested. Never assume raw depth is optical path or a valid metric distance.

## Depth calibration

1. Obtain a permitted daylight reference frame and stable camera metadata.
2. Obtain raw metric or relative depth in the distance (not disparity) convention.
   If it is axial depth, use documented fx, fy, cx, cy to convert each pixel to
   ray distance: r = z sqrt(1 + ((x-cx)/fx)^2 + ((y-cy)/fy)^2).
   Assumes rectified pinhole camera with no skew; lens distortion must be
   corrected and intrinsics verified separately.
3. Mark independently measured landmark distances and choose distinct fit and
   check landmarks. Calibrate using median fit ratio (true distance/raw path).
   Local median patches reduce isolated pixel errors. Require non-overlap between
   fit and check patches; reject invalid depth and ambiguous sky pixels.
4. Report holdout landmark MAE, fit-distance range and extrapolated fraction.
   No confidence interval, no per-pixel accuracy guarantee. Scale-only
   calibration cannot fix nonlinear depth bias.
5. Supply a documented approximate sky optical path if a sky mask is used;
   it is not a geometric distance. Unmasked sky cannot be detected automatically.

## Image validation

Input pairs should be geometrically aligned, comparable in illumination/exposure,
permissioned, and have a boolean mask excluding moved objects, sky as appropriate,
and registration failures. A tool now compares linear-light RGB MAE/RMSE and
spatial luminance contrast error with the unchanged reference baseline. Require
explicit attestations for alignment, comparable lighting and image permission;
these are not automatically verified. Metrics are basic, not perceptual/ scientific
certification. Evaluate multiple independent regions and held-out episodes.

## Candidate data and access

- NOAA GHCNh (current station weather archive):
  https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
  Candidate ground visibility and weather route; select a station and verify
  the actual visibility field, convention, time coverage, quality flags and
  spatial closeness before building a data match.
- NOAA ISD was superseded and has no updates after August 24, 2025, per
  https://www.nesdis.noaa.gov/news/service-location-change-integrated-surface-data-global-hourly .
  Use archive only for historical reproductions.
- ACDC adverse-condition dataset (https://acdc.vision.ee.ethz.ch/) has matching
  clear-scene correspondences and fog examples. Non-commercial license, not
  pixel-perfect registration, not matched Indian pollution observations. Only
  consider for an isolated permitted research evaluation, not production
  training or redistribution. No data obtained or embedded.

Priority: use own or permissioned fixed-camera Indian photographs paired with
ground PM and observed visibility. Confirm timestamps/permissions/geometry and
optics before selecting any city. Current development remains synthetic tests only.
