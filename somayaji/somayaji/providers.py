"""Offline snapshot adapter for Open-Meteo/CAMS. Modeled values never become observations."""
from datetime import datetime, timezone
from .models import Environment, EstimateRequest
from .observations import utc, distance_km
from .agent import estimate_tool

AIR_DOC="https://open-meteo.com/en/docs/air-quality-api"
WEATHER_DOC="https://open-meteo.com/en/docs"
def _hour(payload, requested, fields, units):
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("Request provider payloads with timezone=UTC.")
    hourly=payload.get("hourly",{})
    times=hourly.get("time",[])
    if len(times)!=len(set(times)):
        raise ValueError("Duplicate provider hours.")
    for f in fields:
        if payload.get("hourly_units",{}).get(f) not in units[f]:
            raise ValueError(f"Unexpected provider unit for {f}.")
        if len(hourly.get(f,[]))!=len(times):
            raise ValueError(f"Provider series length mismatch for {f}.")
    if not times: raise ValueError("No provider hours.")
    if requested.minute or requested.second or requested.microsecond:
        raise ValueError("Select an exact UTC hour; no interpolation in this release.")
    key=requested.strftime("%Y-%m-%dT%H:%M")
    if key not in times: raise ValueError("Requested hour missing from provider.")
    idx=times.index(key)
    values={f:hourly[f][idx] for f in fields}
    if any(v is None for v in values.values()): raise ValueError("Missing provider value; no silent filling.")
    return values

def from_open_meteo(air, weather, timestamp, latitude, longitude, max_grid_offset_km=100):
    when=utc(timestamp)
    if not (-90<=latitude<=90 and -180<=longitude<=180):
        raise ValueError("Invalid requested coordinates.")
    grids={}
    for name,p in (("air_quality",air),("weather",weather)):
        lat,lon=p.get("latitude"),p.get("longitude")
        if not isinstance(lat,(float,int)) or not isinstance(lon,(float,int)) or not(-90<=lat<=90 and -180<=lon<=180):
            raise ValueError(f"Missing or invalid {name} grid coordinates.")
        offset=distance_km(latitude,longitude,lat,lon)
        if offset>max_grid_offset_km: raise ValueError("Provider grid too distant from requested location.")
        grids[name]={"latitude":lat,"longitude":lon,"offset_km":offset}
    a=_hour(air,when,["pm2_5","pm10"],{"pm2_5":["µg/m³","μg/m³"],"pm10":["µg/m³","μg/m³"]})
    w=_hour(weather,when,["relative_humidity_2m","temperature_2m","wind_speed_10m","wind_direction_10m"],{"relative_humidity_2m":["%"],"temperature_2m":["°C"],"wind_speed_10m":["m/s"],"wind_direction_10m":["°"]})
    env=Environment(pm25_ug_m3=a["pm2_5"],pm10_ug_m3=a["pm10"],relative_humidity_pct=w["relative_humidity_2m"],temperature_c=w["temperature_2m"],wind_speed_m_s=w["wind_speed_10m"],wind_direction_deg=w["wind_direction_10m"]%360 if w["wind_direction_10m"]==360 else w["wind_direction_10m"],timestamp=when.isoformat(),data_kind="modeled",source="Open-Meteo/CAMS air-quality and modeled weather snapshots")
    report=estimate_tool(EstimateRequest(environment=env))
    report["provider_provenance"]={"air_docs":AIR_DOC,"weather_docs":WEATHER_DOC,"requested":{"latitude":latitude,"longitude":longitude,"utc":when.isoformat()},"grids":grids,"data_kind":"modeled","visibility_used":False}
    report["warnings"].append("Weather and CAMS grid estimates are not local surface measurements; grid offset is not a measure of representativeness.")
    return report
