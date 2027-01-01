# v0.2 environmental intelligence and calibration

## Data source review and routing

- CPCB station data: candidate primary Indian ground observations. Confirm access,
  permission, station metadata, instrument and averaging period before use.
- OpenAQ v3 — https://docs.openaq.org/resources/measurements
  Potential source of ground readings. Requires API key:
  https://docs.openaq.org/using-the-api/api-key .
  Select matching station/parameter/unit, check flags, attribution/license and
  aggregation periods. No key requested yet, no API connector implemented.
- Open-Meteo/CAMS air-quality forecast — https://open-meteo.com/en/docs/air-quality-api
  Modeled hourly values, useful for scenario generation where ground data are
  absent. Not an observation. Request UTC, pm2_5 and pm10.
- Open-Meteo weather forecast — https://open-meteo.com/en/docs
  Request UTC, relative_humidity_2m, temperature_2m, wind_speed_10m,
  wind_direction_10m, wind_speed_unit=ms. Use model data as context.
  Verify commercial-use terms and attribution before production.
- Actual visibility source: surface observatory or airport sensor near the scene
  with defined convention, timestamps, and metadata; station selection is pending.

We implemented an offline adapter for saved provider responses and tested against
clearly synthetic snapshots. No live provider call, no real observations or
station access, no API key embedded. The broad 100 km grid-offset sanity bound
is not a scientific station-match rule, and grid representativeness is uncertain.

## Calibration tool

The training target is measured visibility converted to extinction with the
reported convention. The predictor design has fine scattering with the fixed
humidity multiplier, fine absorption, and coarse extinction. Fit three positive
or zero coefficients via exhaustive nonnegative least-squares active-set search.
Keep background and growth priors fixed. Require a full rank and sufficiently
conditioned normalized design; no fitting when inputs are nonidentifiable.

Quality checks default to within 30 minutes and 3 km of the same scene across
PM, weather and visibility station reports. Reject fog, precipitation and RH ≥90%
in this first aerosol-only model. These are adjustable exploratory thresholds,
not verified adequacy. Require ≥8 training and ≥4 holdout records across at least
two distinct episodes each. No shared UTC date or episode across splits. Real
research will need much greater coverage, contiguous blocks across midnight,
multiple sites, station uncertainty, averaging interval checks and predeclared
acceptance thresholds. Avoid reuse of holdout data for iterative model selection.

On synthetic observations constructed from known coefficients 4.2, 0.8,
and 0.7 m²/g, the fitted coefficients recover the generating coefficients to
floating-point precision, demonstrating algorithm correctness. Holdout synthetic
error does not establish atmospheric validity; the model generated those data.

No automatic image depth or matched real photographs yet. Next: permissioned
fixed-view image series and independently recorded actual visibility with
ground PM, weather and metadata. Do not publish modeled data as actual city readings.
