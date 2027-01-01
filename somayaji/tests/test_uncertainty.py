import unittest
from datetime import datetime,timedelta,timezone
from somayaji.uncertainty import CalibrationPlan,calibrated_evaluation
from somayaji.observations import Observation
from test_environmental_intelligence import sample

def expanded():
    base=sample()[:4];rows=[]
    for i in range(16):
        for j,o in enumerate(base):
            stamp=(datetime(2026,11,1,tzinfo=timezone.utc)+timedelta(days=i,hours=j)).isoformat()
            data=o.model_dump();data.update(observation_id=f"{i}-{j}",episode_id=f"e{i}",split="train" if i<14 else "holdout",scene_time=stamp,pm_time=stamp,weather_time=stamp,visibility_time=stamp)
            rows.append(Observation(**data))
    return rows

def plan(**kwargs):
    d=dict(calibration_episode_ids=[f"e{i}" for i in range(4,14)],interval_coverage=.9,max_holdout_extinction_mae_km_inv=.1,max_holdout_mor_mae_km=1,min_holdout_episode_coverage=.8,min_holdout_episodes=2,threshold_rationale="Synthetic example only")
    d.update(kwargs);return CalibrationPlan(**d)

class Uncertainty(unittest.TestCase):
    def test_synthetic_not_promoted(self):
        r=calibrated_evaluation(expanded(),plan());self.assertFalse(r["optical_gate_passed"]);self.assertFalse(r["scientific_validation_complete"]);self.assertEqual(r["episode_counts"],{"fit":4,"calibration":10,"test":2})
    def test_holdout_no_fit_or_radius_leak(self):
        rows=expanded();a=calibrated_evaluation(rows,plan());rows[-1]=rows[-1].model_copy(update={"visibility_km":123.0});b=calibrated_evaluation(rows,plan());self.assertEqual(a["coefficients_m2_g"],b["coefficients_m2_g"]);self.assertEqual(a["calibration_radius_km_inv"],b["calibration_radius_km_inv"])
    def test_calibration_count(self):
        with self.assertRaisesRegex(ValueError,"Too few"):calibrated_evaluation(expanded(),plan(interval_coverage=.99))
    def test_holdout_episode_leak(self):
        with self.assertRaisesRegex(ValueError,"leakage"):calibrated_evaluation(expanded(),plan(calibration_episode_ids=["e15"]))
    def test_fit_date_leak(self):
        rows=expanded();rows[-1]=rows[-1].model_copy(update={"scene_time":rows[0].scene_time})
        with self.assertRaisesRegex(ValueError,"leakage"):calibrated_evaluation(rows,plan())
    def test_unknown_calibration_id(self):
        with self.assertRaisesRegex(ValueError,"Unknown"):calibrated_evaluation(expanded(),plan(calibration_episode_ids=["unknown"]))
    def test_interval_order(self):
        r=calibrated_evaluation(expanded(),plan())
        for p in r["holdout_predictions"]:
            self.assertLessEqual(p["range_km_inv"][0],p["prediction_km_inv"])
            self.assertGreaterEqual(p["range_km_inv"][1],p["prediction_km_inv"])
    def test_feature_extrapolation(self):
        rows=expanded();rows[-1]=rows[-1].model_copy(update={"pm25_ug_m3":1000.,"pm10_ug_m3":1500.})
        r=calibrated_evaluation(rows,plan());self.assertFalse(r["criteria"]["all_test_inside_feature_box"])
