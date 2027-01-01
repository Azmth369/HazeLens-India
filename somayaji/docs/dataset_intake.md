# v0.4 — Real-world dataset intake

No verified fixed-camera Indian photo/PM/visibility/weather pairs were available
in the workspace. An empty real dataset is deliberately retained; the registry
does not claim validated observations.

Candidate sources:
- NOAA GHCNh, https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
  (station visibility, wind, humidity and temperature; need actual station,
  field convention, quality flags and matching time window).
- CPCB / OpenAQ for ground PM; verify access, use and aggregation.
- O-HAZE, https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/ — 45 paired outdoor
  scenes with machine-generated real haze and comparable illumination. Useful
  candidate image benchmark, not India or measured PM, permissions require
  verification; no data downloaded.
- ACDC is noncommercial and clear/fog views are not necessarily aligned.
  Keep separate from commercial or pollution calibration.
- Primary pilot: a permitted fixed camera at one Indian location, with consistent
  focal length/exposure and independently measured landmark path distances.

Manifest accepts only local artifacts whose SHA-256, sources, usage rights and
timestamps are declared; checks camera identity, geometry attestations, station
proximity/time, image dimensions, and holdout leakage across scene, date, episode,
observation and image bytes. Files stay local; do not upload photographs to the
public repository without explicit redistribution permission. This strict
cross-scene split is for generalization; within-scene evaluation should use a
separate design, not silently weaken the gate. Current intake requires non-fog
aerosol calibration conditions. Separate fog validation remains to be developed.
