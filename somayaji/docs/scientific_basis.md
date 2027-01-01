# Scientific basis and limits (v0.1.0)

## Evidence reviewed

- Pitchford et al. (2007), Revised algorithm for estimating light extinction
  from IMPROVE particle speciation data.
  https://pubmed.ncbi.nlm.nih.gov/18069456/
  The IMPROVE formulation uses measured aerosol components and moisture adjustments.
  Our aggregate PM proxy is not an implementation of revised IMPROVE because we
  lack speciation and local coefficients.
- EPA visibility report Appendix C:
  https://19january2017snapshot.epa.gov/sites/production/files/2015-05/documents/appc.pdf
  Illustrates species-specific efficiencies, a 0.6 m²/g coarse-particle coefficient,
  and humidity growth. The fine scattering 3, absorption 0.4, growth exponent 0.5
  and hygroscopic fraction 0.75 used here are editable illustrative priors, not
  Indian empirical estimates.
- Singh and Dey (2012), Influence of aerosol composition on visibility in megacity Delhi.
  https://doi.org/10.1016/j.atmosenv.2012.08.048
  Supports separating aerosol types and fog, and the 2% contrast convention.
- Tiwari et al. (2015), Aerosol optical properties and their relationship with
  meteorological parameters during wintertime in Delhi, India.
  https://doi.org/10.1016/j.atmosres.2014.10.003
  Motivates using local meteorology and optical observations for calibration.
- Ali et al. (2023), Analysis of aerosol liquid water content and its role in
  visibility reduction in Delhi. https://pubmed.ncbi.nlm.nih.gov/36639001/
  Supports humidity-dependent growth and chemistry; does not validate our growth curve.
- He, Sun and Tang (2011), Single Image Haze Removal Using Dark Channel Prior.
  https://viplab.fudan.edu.cn/vip/attachments/download/3244/single_image_haze_removal_using_dark_channel_prior.pdf
  Background on the atmospheric image-formation equation.
- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md
  Candidate future depth-estimation tool. No model downloaded or evaluated in v0.1.

## Equations and units

Total proxy extinction = background molecular + fine scattering + fine absorption
+ coarse extinction + supplied fog contribution. Multiplying PM in µg/m³ by mass
extinction efficiency m²/g gives 0.001 km⁻¹ per product unit. This broadband
proxy assumes homogeneous aerosol concentration along the line of sight.

RH growth = max(1, (0.60/(1−min(RH,90)/100))^gamma); the hygroscopic fraction
applies only to fine scattering. This is a heuristic, not an aerosol thermodynamic model.
Fog extinction assumes geometric optics (Qext ≈ 2) for droplets: beta ≈
3 LWC/(2 rho_water r_eff), with unit conversion. It is not inferred from humidity.
Do not provide overlapping PM liquid-water and fog contributions without checking measurement definitions.

For explicitly supplied visibility, use −ln(contrast threshold)/distance:
5% meteorological optical range and 2% contrast range are reported distinctly.
Visibility measured at a station may not represent every viewing direction.

Depth rendering is in linear light. For the same atmospheric light A and reference
extinction beta_ref, I_target = I_ref*T + A*(1−T), where
T = exp(−(beta_target−beta_ref)*d). Distances in km for beta in km⁻¹.
This is exact under the simple shared-airlight image-formation model, not general
weather relighting. Night lighting, sky radiance, spatial gradients, chromatic
scattering, multiple scattering and changing camera exposures are unmodelled.

## Calibration protocol

1. Select a single fixed-view outdoor pilot scene; confirm permission to use
   the images. Delhi or Lucknow are candidates; no selection yet.
2. Collect images, timestamps, positions, exposure information, and known
   landmark distances. Align camera frames and estimate metric depth.
3. Match contemporaneous local visibility (record convention), PM2.5, PM10,
   RH, wind, temperature, precipitation and, if available, aerosol speciation.
   Record station offset, temporal mismatch, provenance, instrument uncertainty.
4. Split by dates/weather episodes before fitting; hold out entire episodes.
   Fit model coefficients on training scenes only, and compare measured
   extinction with proxy extinction. Keep observed visibility as a separate
   constrained route; do not evaluate predicted visibility using the same input target.
5. Report visibility MAE/bias, contrast error for known-distance regions,
   colour error only when camera and lighting are comparable, and scene
   preservation. Compare with constant-haze and measured-visibility baselines.
   Do not treat photorealistic aesthetics as proof of atmospheric accuracy.
6. Report residuals and uncertainty by regime (clear, dry dust, humid haze, fog);
   set acceptance thresholds based on instrument uncertainty and intended use,
   then test on holdout dates. Expand regions only after initial verification.

v0.1 has no matched observational dataset, no empirical calibration, no live
provider integration and no scientific accuracy claim. Synthetic unit tests are
engineering verification only.
