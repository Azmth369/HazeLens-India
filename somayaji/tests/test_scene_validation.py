import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from pydantic import ValidationError
from somayaji.scene import DepthCalibration,calibrate_depth
from somayaji.depth_model import predict_depth_local
from somayaji.image_validation import PairMetadata,compare_pair

def config(**kwargs):
    data={"depth_kind":"relative_range","depth_source":"synthetic raw depth","patch_radius_px":0,
        "landmarks":[{"name":"a","x":0,"y":0,"distance_m":20,"distance_source":"synthetic","split":"fit"},
                     {"name":"b","x":1,"y":0,"distance_m":40,"distance_source":"synthetic","split":"fit"},
                     {"name":"c","x":2,"y":0,"distance_m":60,"distance_source":"synthetic","split":"check"}]}
    data.update(kwargs)
    return DepthCalibration(**data)

class Scene(unittest.TestCase):
    def test_fit_recovers_range(self):
        depth=np.array([[2,4,6],[8,10,12]],dtype=float)
        calibrated,r=calibrate_depth(depth,config())
        np.testing.assert_array_equal(calibrated,depth*10)
        self.assertEqual(r["heldout_landmark_mae_m"],0)
        self.assertAlmostEqual(r["non_sky_extrapolated_fraction"],4/6)
    def test_holdout_not_used_for_scale(self):
        cfg=config()
        cfg.landmarks[2].distance_m=120
        _,r=calibrate_depth(np.array([[2,4,6]]),cfg)
        self.assertEqual(r["metric_scale"],10)
        self.assertEqual(r["heldout_landmark_mae_m"],60)
    def test_missing_intrinsics(self):
        with self.assertRaises(ValidationError):config(depth_kind="metric_axial")
    def test_axial_to_path(self):
        cfg=config(depth_kind="metric_axial",intrinsics={"fx_px":1,"fy_px":1,"cx_px":0,"cy_px":0,"source":"synthetic"})
        a=np.array([[2,4/np.sqrt(2),6/np.sqrt(5)]])
        out,r=calibrate_depth(a,cfg)
        np.testing.assert_allclose(out,np.array([[20,40,60]]))
    def test_sky_requires_source(self):
        with self.assertRaises(ValidationError):config(sky_depth_m=1000)
    def test_explicit_sky(self):
        d=np.array([[2,4,6],[8,10,np.nan]])
        mask=np.array([[False,False,False],[False,False,True]])
        out,r=calibrate_depth(d,config(sky_depth_m=1000,sky_depth_source="synthetic assumption"),mask)
        self.assertEqual(out[1,2],1000)
        self.assertEqual(r["sky_fraction"],1/6)
    def test_missing_sky_mask(self):
        with self.assertRaises(ValueError):calibrate_depth(np.array([[2,4,6]]),config(sky_depth_m=1000,sky_depth_source="synthetic"))
    def test_bad_non_sky_depth(self):
        with self.assertRaises(ValueError):calibrate_depth(np.array([[2,4,-1]]),config())
    def test_overlapping_patches(self):
        with self.assertRaisesRegex(ValueError,"overlap"):calibrate_depth(np.array([[2,4,6]]),config(patch_radius_px=1))
    def test_outside_landmark(self):
        with self.assertRaises(ValueError):calibrate_depth(np.array([[2,4]]),config())
    def test_missing_model_dir(self):
        with self.assertRaises(ValueError):predict_depth_local("unused.png","missing-model")
    def test_optional_model_dependency(self):
        with tempfile.TemporaryDirectory(dir=".") as d:
            with patch.dict("sys.modules",{"torch":None}):
                with self.assertRaises(RuntimeError):predict_depth_local("unused.png",d)

def metadata(**kwargs):
    data=dict(scene_id="synthetic",reference_source="synthetic",target_source="synthetic",alignment_verified=True,exposure_and_lighting_comparable=True,usage_permission_verified=True,dataset_kind="synthetic",notes="Test arrays only")
    data.update(kwargs);return PairMetadata(**data)

class Comparison(unittest.TestCase):
    def setUp(self):
        self.ref=np.zeros((3,3,3),dtype=np.uint8)
        self.obs=np.full((3,3,3),100,dtype=np.uint8)
        self.mask=np.ones((3,3),dtype=bool)
    def test_exact_simulation(self):
        r=compare_pair(self.ref,self.obs,self.obs,self.mask,metadata())
        self.assertEqual(r["simulated"]["linear_rgb_rmse"],0)
        self.assertGreater(r["unchanged_reference_baseline"]["linear_rgb_rmse"],0)
    def test_mask_excludes_changed_object(self):
        altered=self.obs.copy();altered[0,0]=0;self.mask[0,0]=False
        r=compare_pair(self.ref,altered,self.obs,self.mask,metadata())
        self.assertEqual(r["simulated"]["linear_rgb_mae"],0)
        self.assertEqual(r["pixel_count"],8)
    def test_requires_alignment(self):
        with self.assertRaises(ValueError):compare_pair(self.ref,self.obs,self.obs,self.mask,metadata(alignment_verified=False))
    def test_requires_permission(self):
        with self.assertRaises(ValueError):compare_pair(self.ref,self.obs,self.obs,self.mask,metadata(usage_permission_verified=False))
    def test_requires_lighting(self):
        with self.assertRaises(ValueError):compare_pair(self.ref,self.obs,self.obs,self.mask,metadata(exposure_and_lighting_comparable=False))
    def test_reject_invalid_mask(self):
        with self.assertRaises(ValueError):compare_pair(self.ref,self.obs,self.obs,np.zeros((3,3),dtype=bool),metadata())

if __name__=="__main__":unittest.main()
