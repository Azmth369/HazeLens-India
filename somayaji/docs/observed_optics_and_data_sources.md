# v0.7 — Measured optical evidence and research-source triage
Date: 2027-01-01

## First observational benchmark
Five aggregate measurements were transcribed from published study abstracts,
not reconstructed from simulations. These are actual reported aerosol optical
statistics, NOT raw synchronized station/photograph records.

- Soni et al., "Variations in single scattering albedo and Angstrom absorption
  exponent during different seasons at Delhi, India", Atmospheric Environment
  44 (2010), 4355–4363. DOI https://doi.org/10.1016/j.atmosenv.2010.07.058 .
  Delhi PM2.5 aerosol scattering and absorption seasonal means (Apr 2008–Mar 2009).
  Abstract establishes 550 nm SSA reference, but not clearly the individual
  component measurement wavelengths; leave wavelength unknown. No spectral
  extrapolation from these records. Means in inverse megametres.
- Tiwari et al., "Aerosol optical properties and their relationship with
  meteorological parameters during wintertime in Delhi, India", Atmospheric
  Research 153 (2015), 465–479, DOI https://doi.org/10.1016/j.atmosres.2014.10.003 .
  Campaign mean reported for Dec 2011–Mar 2012; 500 nm as summarized by
  Climate & Clean Air Coalition:
  https://www.ccacoalition.org/resources/aerosol-optical-properties-and-their-relationship-meteorological-parameters-during .
  Verify exact instrument scope/wavelengths in full texts before precision use.
  Do not pool this campaign with the PM2.5 seasonal means.

examples/delhi_published_optical_means.json carries attribution and limitations.
examples/delhi_optical_benchmark_result.json contains derived aerosol extinction
and direct transmission at hypothetical path lengths. Individual means do not
provide variability, joint hourly observations, sampled visibility, path-length
distribution, molecular or fog extinction, or photo validation. In particular,
exp(-mean beta*d) is not mean observed transmission.

## Measured optical route
Optional ObservedOpticalLayer accepts measured aerosol scattering and absorption
as a direct alternative to PM proxy, with source/period/scope and wavelength.
Gray approximation explicitly treats reported aerosol extinction as common RGB
value. For spectral power-law scaling, require known wavelength and separate
scattering and absorption exponents with source. Molecular and fog components
can only be added independently with sourced values; do not double-count them.
Effective airlight, scene placement, depth, reference lighting still require
independent evidence. The layer can use a published period mean only as an
illustrative modeled scenario, never as a real particular time/scene measurement.

## Photo and ground-data discovery
- Adarsh Rouniyar, Sapdo Utomo, John A and Pao-Ann Hsiung (2023),
  Air Pollution Image Dataset from India and Nepal.
  DOI https://doi.org/10.34740/KAGGLE/DS/3152196 .
  Authors' README: https://github.com/ICCC-Platform/Air-Pollution-Image-Dataset-From-India-and-Nepal .
  Reports image metadata columns for location, capture year/month/day/hour,
  PM2.5, PM10 and gases, including ITO Delhi and six other Indian regions.
  No RH, visibility, metric depth, exact capture geometry or time-zone convention
  established from README. Mixed photos and video frames pose leakage risk.
  Download is separate from README repository; no images or CSV downloaded.
  Confirm exact artifact license from Kaggle and author terms before use;
  public listing describes noncommercial share-alike terms. No redistribution
  or commercial training until permission and purpose reviewed. Candidate for
  research-only appearance plausibility, not paired photometric validation.
- Sonawani & Patil (2021), Delhi Multi-Site Air-Quality Data Set, CC BY 4.0,
  https://doi.org/10.17632/bzhzr9b64v.1 .
  Six stations, hourly CPCB-derived PM and meteorology (Jun 2018–Oct 2019).
  Cleaned data: assess imputation/QC, station coordinates and timestamp
  interpretation. No visibility or images. Candidate to join independent
  historical station visibility after coverage and distance verification.
- IIT Delhi pollution dataset, https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset
  (CC BY 4.0, Nov 2020–Jan 2021, PM and meteorology from mobile devices,
  cleaned and gridded variants). No visibility/photos; data quality and
  location averaging need review.
- NOAA GHCNh / historical ISD: obtain actual archived surface observations and
  quality/visibility metadata; match only verified contemporaneous station data.
  None of these datasets is yet downloaded or merged.

## Current blocker and next steps
Workspace lacks Torch, Transformers, ONNX runtime and model weights; network
access to external model/data hosts is restricted. No actual pretrained model
inference or photo-validation result is claimed. Priority remains acquiring
permissioned data and a supported model-running environment. To avoid using
an ambiguous or noncommercial dataset for a potential product, collect
permissioned fixed-camera pairs or obtain suitable rights before training.
