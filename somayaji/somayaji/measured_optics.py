"""Direct optical observations: measured aerosol extinction, not a PM proxy."""
import math
from typing import Literal
import numpy as np
from pydantic import Field, model_validator
from .models import InputModel, NonNegative, Positive

class OpticalObservation(InputModel):
    observation_id: str = Field(min_length=1)
    location: str = Field(min_length=1)
    period: str = Field(min_length=1)
    wavelength_nm: float | None = Field(default=None,ge=350,le=900)
    scattering_Mm_inv: NonNegative
    absorption_Mm_inv: NonNegative
    source_url: str = Field(pattern=r"^https?://")
    source_citation: str = Field(min_length=1)
    particle_scope: str = Field(min_length=1)
    statistic: Literal["individual_measurement","published_period_mean"]
    data_kind: Literal["observed","synthetic"]
    notes: str = Field(min_length=1)

    @model_validator(mode="after")
    def positive_extinction(self):
        if self.scattering_Mm_inv+self.absorption_Mm_inv<=0: raise ValueError("Optical extinction must be positive.")
        return self

class MeasuredOptics(InputModel):
    observation: OpticalObservation
    spectral_mode: Literal["gray_from_reported_coefficients","separate_power_laws"]
    scattering_angstrom_exponent: float | None = Field(default=None,ge=-1,le=4)
    absorption_angstrom_exponent: float | None = Field(default=None,ge=-1,le=4)
    exponent_source: str | None=None
    additional_molecular_extinction_550_km_inv: NonNegative=0
    molecular_source: str | None=None
    additional_fog_extinction_km_inv: NonNegative=0
    fog_source: str | None=None

    @model_validator(mode="after")
    def check(self):
        if self.spectral_mode=="separate_power_laws":
            if self.observation.wavelength_nm is None or self.scattering_angstrom_exponent is None or self.absorption_angstrom_exponent is None or not self.exponent_source:
                raise ValueError("Require known measurement wavelength, separate scattering/absorption exponents and provenance for spectral extrapolation.")
        elif self.scattering_angstrom_exponent is not None or self.absorption_angstrom_exponent is not None:
            raise ValueError("Gray mode cannot use exponents.")
        if self.additional_molecular_extinction_550_km_inv and not self.molecular_source: raise ValueError("Additional molecular extinction requires a source.")
        if self.additional_fog_extinction_km_inv and not self.fog_source: raise ValueError("Additional independent fog extinction requires a source.")
        return self

def summarize(o: OpticalObservation, distances_m=(100,500,1000,2000,5000)):
    # 1 inverse megametre = 0.001 inverse kilometre.
    scatter=o.scattering_Mm_inv/1000
    absorb=o.absorption_Mm_inv/1000
    beta=scatter+absorb
    if not math.isfinite(beta) or beta<=0: raise ValueError("Invalid extinction.")
    if any(not math.isfinite(d) or d<0 for d in distances_m): raise ValueError("Invalid distances.")
    return {"observation":o.model_dump(),"aerosol_extinction_km_inv":beta,
            "ratio_of_scattering_to_extinction":scatter/beta,
            "direct_aerosol_transmission":[{"distance_m":d,"transmission":math.exp(-beta*d/1000)} for d in distances_m],
            "warnings":["Aerosol-only extinction: excludes unmeasured molecular, gas and fog contributions.",
                        "Exponential transmission from an aggregate coefficient is a hypothetical uniform path, not average recorded transmission or observed visibility.",
                        "This summary is not paired with a photograph or local PM/weather measurement; no empirical image calibration."]}

def spectral_beta(measured: MeasuredOptics,wavelengths):
    o=measured.observation
    w=np.asarray(wavelengths,dtype=float)
    if w.ndim!=1 or not np.isfinite(w).all() or (w<=0).any(): raise ValueError("Invalid wavelengths.")
    if measured.spectral_mode=="gray_from_reported_coefficients":
        aerosol=np.full(w.shape,(o.scattering_Mm_inv+o.absorption_Mm_inv)/1000)
    else:
        aerosol=o.scattering_Mm_inv/1000*(w/o.wavelength_nm)**(-measured.scattering_angstrom_exponent)+o.absorption_Mm_inv/1000*(w/o.wavelength_nm)**(-measured.absorption_angstrom_exponent)
    beta=aerosol+measured.additional_molecular_extinction_550_km_inv*(w/550)**(-4)+measured.additional_fog_extinction_km_inv
    if not np.isfinite(beta).all(): raise ValueError("Invalid spectral extinction.")
    return beta
