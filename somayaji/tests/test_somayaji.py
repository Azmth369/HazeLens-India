import io
import json
import math
import unittest
import numpy as np
from PIL import Image
from pydantic import ValidationError
from fastapi.testclient import TestClient
from somayaji.api import app
from somayaji.agent import render_tool
from somayaji.models import Environment, AerosolProfile, RenderRequest
from somayaji.physics import estimate, MOR_K, CONTRAST_K
from somayaji.render import render_rgb

def env(**kwargs):
    data = dict(pm25_ug_m3=100, pm10_ug_m3=160, relative_humidity_pct=40)
    data.update(kwargs)
    return Environment(**data)

def result(**kwargs):
    return estimate(env(**kwargs), AerosolProfile())

class OpticsTests(unittest.TestCase):
    def test_mass_balance(self):
        self.assertAlmostEqual(result()["pm_proxy_terms_km_inv"]["coarse_extinction"], 0.036)
    def test_pm_inconsistent_rejected(self):
        with self.assertRaises(ValidationError): env(pm10_ug_m3=99)
    def test_negative_rejected(self):
        with self.assertRaises(ValidationError): env(pm25_ug_m3=-1)
    def test_nan_rejected(self):
        with self.assertRaises(ValidationError): env(pm25_ug_m3=float("nan"))
    def test_missing_data_rejected(self):
        with self.assertRaises(ValidationError): Environment()
    def test_observed_requires_provenance(self):
        with self.assertRaises(ValidationError): env(data_kind="observed")
    def test_mass_unit_conversion(self):
        self.assertAlmostEqual(result()["pm_proxy_terms_km_inv"]["fine_scattering"], .3)
    def test_pm_increases_extinction(self):
        self.assertGreater(result(pm25_ug_m3=150)["extinction_km_inv"], result()["extinction_km_inv"])
    def test_humidity_increases_scatter(self):
        self.assertGreater(result(relative_humidity_pct=85)["extinction_km_inv"], result()["extinction_km_inv"])
        self.assertEqual(result(relative_humidity_pct=85)["pm_proxy_terms_km_inv"]["fine_absorption"], result()["pm_proxy_terms_km_inv"]["fine_absorption"])
    def test_high_humidity_warns(self):
        self.assertTrue(any("capped" in s for s in result(relative_humidity_pct=100)["warnings"]))
    def test_wind_is_not_magic_dehaze(self):
        self.assertEqual(result(wind_speed_m_s=0)["extinction_km_inv"], result(wind_speed_m_s=12)["extinction_km_inv"])
    def test_visibility_precedence(self):
        r=result(visibility=dict(km=2,convention="mor_5_percent",source="synthetic"))
        self.assertAlmostEqual(r["extinction_km_inv"], MOR_K/2)
        self.assertAlmostEqual(r["meteorological_optical_range_km"], 2)
        self.assertIsNone(r["sensitivity"])
    def test_contrast_convention(self):
        r=result(visibility=dict(km=2,convention="contrast_2_percent",source="synthetic"))
        self.assertAlmostEqual(r["extinction_km_inv"], CONTRAST_K/2)
    def test_fog_units(self):
        r=result(fog=dict(liquid_water_g_m3=.1,effective_radius_um=10,source="synthetic"))
        self.assertAlmostEqual(r["pm_proxy_terms_km_inv"]["fog_extinction"], 15)
    def test_fog_not_added_to_measured_visibility(self):
        r=result(visibility=dict(km=1,convention="mor_5_percent",source="synthetic"),fog=dict(liquid_water_g_m3=.1,effective_radius_um=10,source="synthetic"))
        self.assertAlmostEqual(r["extinction_km_inv"], MOR_K)
    def test_sensitivity_explicit(self):
        r=result()
        self.assertLess(r["sensitivity"]["extinction_km_inv_low"],r["extinction_km_inv"])
        self.assertGreater(r["sensitivity"]["extinction_km_inv_high"],r["extinction_km_inv"])

class RenderTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((1,3,3),dtype=np.uint8)
        self.depth=np.array([[0, 100, 1000]],dtype=float)
    def test_identity(self):
        image=np.array([[[0,128,255],[10,50,80],[200,135,1]]],dtype=np.uint8)
        np.testing.assert_array_equal(render_rgb(image,self.depth,1,1,(1,1,1)),image)
    def test_distance(self):
        out=render_rgb(self.rgb,self.depth,1,0,(1,1,1))
        self.assertEqual(out[0,0,0],0)
        self.assertGreater(out[0,2,0],out[0,1,0])
    def test_linear_light(self):
        out=render_rgb(self.rgb,np.array([[0,0,math.log(2)*1000]]),1,0,(1,1,1))
        self.assertEqual(out[0,2,0],188) # 50% linear light -> sRGB 188, not 128
    def test_clearer_reference_required(self):
        with self.assertRaises(ValueError): render_rgb(self.rgb,self.depth,.5,1,(1,1,1))
    def test_depth_invalid(self):
        with self.assertRaises(ValueError): render_rgb(self.rgb,np.array([[0, -1, 3]]),1,0,(1,1,1))
        with self.assertRaises(ValueError): render_rgb(self.rgb,np.array([[0, np.nan, 3]]),1,0,(1,1,1))
    def test_shape_invalid(self):
        with self.assertRaises(ValueError): render_rgb(self.rgb,np.zeros((3,1)),1,0,(1,1,1))
    def buffers(self):
        b=io.BytesIO(); Image.fromarray(self.rgb).save(b,format="PNG")
        d=io.BytesIO(); np.save(d,self.depth)
        request=RenderRequest(environment=env(),baseline_extinction_km_inv=0,baseline_source="synthetic",depth_source="synthetic",airlight_srgb=(1,1,1))
        return request,b.getvalue(),d.getvalue()
    def test_end_to_end_reproducible(self):
        request,a,b=self.buffers()
        image,report=render_tool(request,a,b)
        self.assertEqual(image,render_tool(request,a,b)[0])
        self.assertEqual(report["render"]["width"],3)
        self.assertEqual(len(report["render"]["reference_sha256"]),64)
    def test_api_end_to_end(self):
        request,a,b=self.buffers()
        with TestClient(app) as client:
            res=client.post("/v1/render",data={"request_json":request.model_dump_json()},files={"photo":("test.png",a,"image/png"),"depth_npy":("depth.npy",b,"application/octet-stream")})
            self.assertEqual(res.status_code,200,res.text)
            self.assertIn("image_png_base64",res.json())
    def test_api_invalid(self):
        with TestClient(app) as client:
            self.assertEqual(client.post("/v1/estimate",json={"environment":{}}).status_code,422)
            self.assertEqual(client.get("/health").status_code,200)
    def test_api_estimate(self):
        with TestClient(app) as client:
            res=client.post("/v1/estimate",json={"environment":env().model_dump()})
            self.assertEqual(res.status_code,200,res.text)
            self.assertAlmostEqual(res.json()["extinction_km_inv"],result()["extinction_km_inv"])

if __name__ == "__main__":
    unittest.main()
