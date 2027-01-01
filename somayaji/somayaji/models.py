from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator

NonNegative = Annotated[float, Field(ge=0, strict=True)]
Positive = Annotated[float, Field(gt=0, strict=True)]
UnitInterval = Annotated[float, Field(ge=0, le=1, strict=True)]

class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Visibility(InputModel):
    km: Positive
    convention: Literal["mor_5_percent", "contrast_2_percent"]
    source: str = Field(min_length=1)

class Fog(InputModel):
    liquid_water_g_m3: NonNegative
    effective_radius_um: Positive
    source: str = Field(min_length=1)

class Environment(InputModel):
    pm25_ug_m3: NonNegative | None = None
    pm10_ug_m3: NonNegative | None = None
    relative_humidity_pct: Annotated[float, Field(ge=0, le=100, strict=True)] | None = None
    visibility: Visibility | None = None
    fog: Fog | None = None
    wind_speed_m_s: NonNegative | None = None
    wind_direction_deg: Annotated[float, Field(ge=0, lt=360, strict=True)] | None = None
    temperature_c: float | None = None
    location_label: str | None = None
    timestamp: str | None = None
    data_kind: Literal["hypothetical", "observed", "mixed", "modeled"] = "hypothetical"
    source: str | None = None

    @model_validator(mode="after")
    def validate_physics(self):
        if self.pm25_ug_m3 is not None and self.pm10_ug_m3 is not None and self.pm10_ug_m3 < self.pm25_ug_m3:
            raise ValueError("PM10 includes PM2.5; PM10 must be >= PM2.5 for comparable observations.")
        if self.visibility is None and (self.pm25_ug_m3 is None or self.pm10_ug_m3 is None or self.relative_humidity_pct is None):
            raise ValueError("Supply visibility or PM2.5, PM10 and relative humidity.")
        if self.data_kind != "hypothetical" and not self.source:
            raise ValueError("Non-hypothetical inputs require source provenance.")
        return self

class AerosolProfile(InputModel):
    # Explicitly illustrative research priors, NOT calibrated Indian coefficients.
    fine_scattering_m2_g: NonNegative = 3.0
    fine_absorption_m2_g: NonNegative = 0.4
    coarse_extinction_m2_g: NonNegative = 0.6
    humidity_gamma: NonNegative = 0.5
    hygroscopic_scattering_fraction: UnitInterval = 0.75
    molecular_extinction_km_inv: Positive = 0.01

class EstimateRequest(InputModel):
    environment: Environment
    profile: AerosolProfile = Field(default_factory=AerosolProfile)

class RenderRequest(EstimateRequest):
    baseline_extinction_km_inv: NonNegative
    baseline_source: str = Field(min_length=1)
    depth_source: str = Field(min_length=1)
    airlight_srgb: tuple[UnitInterval, UnitInterval, UnitInterval]
