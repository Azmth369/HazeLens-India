# v0.6 — Layered spectral-approximation rendering

Model each viewing ray as contiguous near-to-far slabs with user-supplied
environmental states, effective source functions (airlight), and boundaries.
The layer lengths are limited by each pixel's calibrated optical path distance.
For constant source function S and optical depth tau, the slab solution
is I_out = I_in exp(-tau) + S(1-exp(-tau)). Composite far-to-near so the nearest
layer attenuates radiation from all layers behind it. Reference is approximated
as clear scene radiance, with explicit attestation; no dehazing or recovery of
lost geometry. Same camera and illumination are assumed.

At nominal wavelengths [650,550,450] nm, approximate aerosol extinction using
beta(lambda) = beta(550) (lambda/550)^(-Angstrom exponent), molecular scattering
as lambda^-4, and fog as gray extinction. PM broadband proxy interpreted as a
550 nm proxy for this exploratory approximation; not a measured spectrum.
If total visibility is supplied, use gray total extinction instead of adding PM
or applying unverified spectral decomposition. Angstrom exponent and airlight
must have source or assumption labels. No distinct spectral absorption model,
camera sensitivity convolution, multiple scattering, lighting solver, or
three-dimensional plume field. Wind and RH cannot uniquely determine the slabs.
The model supports depth-varying conditions, not arbitrary independent scene
relighting or actual plume position estimation.

References:
- Single Calculus Chain theoretical basis (extinction Ångström exponent and
  path optical depth): https://docs.scc.imaa.cnr.it/en/latest/lidar_retrievals/lidar_retrievals.html
- Radiative transfer lecture, optical depth and source function:
  https://home.ifa.hawaii.edu/users/kud/teaching_16/3_Radiative_transfer.pdf

Tests include equivalence to single gray layer, subdivision invariance, order
dependence, zero path identity, spectral dependence, coverage safety, and API
end-to-end encoding. All use synthetic test arrays/proxy parameters. The
v0.6 pipeline is executable but not empirically calibrated against real Indian
images, so do not describe it as a real-world validated predictor.

## Run
```sh
python -m somayaji.cli render-layered examples/layered_render.json clear.png depth.npy output.png report.json
```
Use a genuinely approximately haze-free, permitted, aligned reference and
calibrated metric path depth. The provided JSON is a purely hypothetical demo.
Local API endpoint POST /v1/render-layered accepts request_json, photo, depth_npy.
No production deployment. Require independent observational validation and
infrastructure/security review before connecting HazeLens India.
