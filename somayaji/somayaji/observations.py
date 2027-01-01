"""Normalize and quality-check time-aligned environmental data."""
from datetime import datetime, timezone
from math import radians, sin, cos, asin, sqrt, isfinite
from typing import Literal
from pydantic import Field, model_validator
from .models import InputModel, Environment, NonNegative, Visibility

def utc(value: str) -> datetime:
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Timestamp must include an explicit offset or Z.")
    return t.astimezone(timezone.utc)

def distance_km(lat1, lon1, lat2, lon2):
    a,b,c,d = map(radians, (lat1,lon1,lat2,lon2))
    return 6371.0088 * 2 * asin(sqrt(min(1, sin((c-a)/2)**2 + cos(a)*cos(c)*sin((d-b)/2)**2)))

class Observation(InputModel):
    observation_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    split: Literal["train", "holdout"]
    scene_lat: float = Field(ge=-90,le=90)
    scene_lon: float = Field(ge=-180,le=180)
    scene_time: str
    pm_station_lat: float = Field(ge=-90,le=90)
    pm_station_lon: float = Field(ge=-180,le=180)
    pm_time: str
    weather_station_lat: float = Field(ge=-90,le=90)
    weather_station_lon: float = Field(ge=-180,le=180)
    weather_time: str
    visibility_station_lat: float = Field(ge=-90,le=90)
    visibility_station_lon: float = Field(ge=-180,le=180)
    visibility_time: str
    pm_source: str = Field(min_length=1)
    weather_source: str = Field(min_length=1)
    visibility_source: str = Field(min_length=1)
    pm25_ug_m3: NonNegative
    pm10_ug_m3: NonNegative
    relative_humidity_pct: float = Field(ge=0, le=100)
    visibility_km: float = Field(gt=0)
    visibility_convention: Literal["mor_5_percent","contrast_2_percent"]
    fog_present: bool
    precipitation_present: bool
    kind: Literal["observed","synthetic"]
    @model_validator(mode="after")
    def validate_values(self):
        for t in (self.scene_time,self.pm_time,self.weather_time,self.visibility_time): utc(t)
        if self.pm10_ug_m3 < self.pm25_ug_m3:
            raise ValueError("PM10 cannot be below PM2.5.")
        return self
    def environment(self):
        return Environment(pm25_ug_m3=self.pm25_ug_m3,pm10_ug_m3=self.pm10_ug_m3,relative_humidity_pct=self.relative_humidity_pct,data_kind="observed" if self.kind=="observed" else "hypothetical",source=self.pm_source+"; "+self.weather_source,timestamp=utc(self.scene_time).isoformat())

def quality_reason(o: Observation, max_minutes=30, max_km=3):
    for name in ("pm","weather","visibility"):
        lag=abs((utc(getattr(o,name+"_time"))-utc(o.scene_time)).total_seconds())/60
        if lag>max_minutes: return f"{name} temporal mismatch {lag:.1f} min"
        km=distance_km(o.scene_lat,o.scene_lon,getattr(o,name+"_station_lat"),getattr(o,name+"_station_lon"))
        if km>max_km: return f"{name} spatial mismatch {km:.2f} km"
    if o.fog_present or o.precipitation_present or o.relative_humidity_pct>=90:
        return "fog, precipitation or near saturation outside this aerosol calibration regime"
    return None
