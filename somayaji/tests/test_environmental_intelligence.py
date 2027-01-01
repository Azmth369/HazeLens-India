import json
import unittest
from datetime import datetime, timedelta, timezone
from pydantic import ValidationError
from somayaji.providers import from_open_meteo
from somayaji.observations import Observation, utc, quality_reason
from somayaji.calibration import calibrate, _design
from somayaji.models import AerosolProfile
from somayaji.physics import MOR_K

def snapshots():
    air={"latitude":28.6,"longitude":77.2,"utc_offset_seconds":0,"hourly_units":{"pm2_5":"µg/m³","pm10":"µg/m³"},"hourly":{"time":["2026-12-01T00:00"],"pm2_5":[100],"pm10":[180]}}
    weather={"latitude":28.6,"longitude":77.2,"utc_offset_seconds":0,"hourly_units":{"relative_humidity_2m":"%","temperature_2m":"°C","wind_speed_10m":"m/s","wind_direction_10m":"°"},"hourly":{"time":["2026-12-01T00:00"],"relative_humidity_2m":[65],"temperature_2m":[12],"wind_speed_10m":[2],"wind_direction_10m":[360]}}
    return air,weather

def sample():
    rows=[]
    for day in range(4):
        for j in range(4):
            stamp=(datetime(2026,12,1,tzinfo=timezone.utc)+timedelta(days=day,hours=j)).isoformat()
            data=dict(observation_id=f"{day}-{j}",episode_id=f"e{day}",split="train" if day<2 else "holdout",scene_lat=28.6,scene_lon=77.2,scene_time=stamp,pm_source="synthetic",weather_source="synthetic",visibility_source="synthetic",
                      pm25_ug_m3=45+day*17+j*11,pm10_ug_m3=45+day*17+j*11+15+(j%2)*70,relative_humidity_pct=40+j*13,visibility_km=1,visibility_convention="mor_5_percent",fog_present=False,precipitation_present=False,kind="synthetic")
            for name in ("pm","weather","visibility"):
                data.update({name+"_station_lat":28.6,name+"_station_lon":77.2,name+"_time":stamp})
            o=Observation(**data)
            x=_design(o,AerosolProfile())
            beta=sum(a*b for a,b in zip(x,[4.2,.8,.7]))+.01
            data["visibility_km"]=MOR_K/beta
            rows.append(Observation(**data))
    return rows

class ProviderTests(unittest.TestCase):
    def test_modeled_not_observed(self):
        a,w=snapshots()
        r=from_open_meteo(a,w,"2026-12-01T05:30:00+05:30",28.6,77.2)
        self.assertEqual(r["environment"]["data_kind"],"modeled")
        self.assertEqual(r["environment"]["wind_direction_deg"],0)
        self.assertFalse(r["provider_provenance"]["visibility_used"])
    def test_wrong_units(self):
        a,w=snapshots();w["hourly_units"]["wind_speed_10m"]="km/h"
        with self.assertRaises(ValueError):from_open_meteo(a,w,"2026-12-01T00:00Z",28.6,77.2)
    def test_missing_hour(self):
        a,w=snapshots()
        with self.assertRaises(ValueError):from_open_meteo(a,w,"2026-12-01T01:00Z",28.6,77.2)
    def test_missing_value(self):
        a,w=snapshots();a["hourly"]["pm2_5"]=[None]
        with self.assertRaises(ValueError):from_open_meteo(a,w,"2026-12-01T00:00Z",28.6,77.2)
    def test_invalid_timestamp(self):
        with self.assertRaises(ValueError):utc("2026-12-01T00:00")
    def test_remote_grid(self):
        a,w=snapshots();a["latitude"]=40
        with self.assertRaises(ValueError):from_open_meteo(a,w,"2026-12-01T00:00Z",28.6,77.2)
    def test_non_hour_timestamp(self):
        a,w=snapshots()
        with self.assertRaises(ValueError):from_open_meteo(a,w,"2026-12-01T00:15Z",28.6,77.2)

class CalibrationTests(unittest.TestCase):
    def test_synthetic_recovery(self):
        r=calibrate(sample())
        self.assertEqual(r["dataset_kind"],"synthetic")
        self.assertAlmostEqual(r["fitted_profile"]["fine_scattering_m2_g"],4.2)
        self.assertAlmostEqual(r["fitted_profile"]["fine_absorption_m2_g"],.8)
        self.assertAlmostEqual(r["fitted_profile"]["coarse_extinction_m2_g"],.7)
        self.assertLess(r["holdout_metrics"]["extinction_mae_km_inv"],1e-10)
        self.assertGreater(r["holdout_baseline_metrics"]["extinction_mae_km_inv"],.01)
    def test_episode_leakage(self):
        rows=sample(); rows[-1]=rows[-1].model_copy(update={"episode_id":"e0"})
        with self.assertRaisesRegex(ValueError,"leakage"):calibrate(rows)
    def test_date_leakage(self):
        rows=sample();rows[-1]=rows[-1].model_copy(update={"scene_time":rows[0].scene_time})
        with self.assertRaisesRegex(ValueError,"leakage"):calibrate(rows)
    def test_duplicate_rejected(self):
        rows=sample();rows[-1]=rows[0]
        with self.assertRaisesRegex(ValueError,"Duplicate"):calibrate(rows)
    def test_spatial_mismatch(self):
        o=sample()[0].model_copy(update={"visibility_station_lat":30})
        self.assertIn("spatial",quality_reason(o))
    def test_temporal_mismatch(self):
        o=sample()[0].model_copy(update={"pm_time":"2026-12-01T02:00Z"})
        self.assertIn("temporal",quality_reason(o))
    def test_fog_excluded(self):
        o=sample()[0].model_copy(update={"fog_present":True})
        self.assertIn("fog",quality_reason(o))
    def test_quality_and_sample_minimum(self):
        rows=sample();rows[0]=rows[0].model_copy(update={"fog_present":True})
        with self.assertRaisesRegex(ValueError,"quality checks"):calibrate(rows)
    def test_collinear_conditions_rejected(self):
        rows=[o.model_copy(update={"relative_humidity_pct":40}) for o in sample()]
        with self.assertRaisesRegex(ValueError,"independently varying"):calibrate(rows)
    def test_mixed_synthetic_and_observed_rejected(self):
        rows=sample();rows[-1]=rows[-1].model_copy(update={"kind":"observed"})
        with self.assertRaisesRegex(ValueError,"mix"):calibrate(rows)
    def test_holdout_not_used_to_fit(self):
        rows=sample()
        a=calibrate(rows)["fitted_profile"]
        rows[-1]=rows[-1].model_copy(update={"visibility_km":100})
        b=calibrate(rows)["fitted_profile"]
        self.assertEqual(a,b)

if __name__=="__main__": unittest.main()
