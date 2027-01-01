import io, unittest
import numpy as np
from PIL import Image
from pydantic import ValidationError
from fastapi.testclient import TestClient
from somayaji.layered import Layer,LayeredRequest,render_layered,layer_beta
from somayaji.render import render_rgb
from somayaji.agent import layered_tool
from somayaji.api import app
from somayaji.physics import MOR_K

def layer(**kwargs):
    d=dict(name="synthetic",environment={"visibility":{"km":MOR_K,"convention":"mor_5_percent","source":"synthetic"}},aerosol_angstrom_exponent=1.2,exponent_source="synthetic",effective_airlight_srgb=(1.,1.,1.),airlight_source="synthetic")
    d.update(kwargs);return Layer(**d)

def req(*layers,**kwargs):
    d=dict(layers=list(layers),reference_clear_attested=True,reference_source="synthetic",depth_source="synthetic")
    d.update(kwargs);return LayeredRequest(**d)

class Layered(unittest.TestCase):
    def setUp(self):self.rgb=np.zeros((1,3,3),dtype=np.uint8);self.depth=np.array([[0.,100.,1000.]])
    def test_gray_matches_baseline(self):
        a,_=render_layered(self.rgb,self.depth,req(layer()))
        np.testing.assert_array_equal(a,render_rgb(self.rgb,self.depth,1,0,(1,1,1)))
    def test_layer_subdivision_invariance(self):
        a,_=render_layered(self.rgb,self.depth,req(layer(end_distance_m=400),layer()))
        b,_=render_layered(self.rgb,self.depth,req(layer()))
        np.testing.assert_array_equal(a,b)
    def test_ordering_with_different_sources(self):
        front=layer(end_distance_m=500,effective_airlight_srgb=(1.,0.,0.))
        back=layer(effective_airlight_srgb=(0.,0.,1.))
        out,_=render_layered(self.rgb,self.depth,req(front,back))
        self.assertGreater(out[0,2,0],out[0,2,2])
    def test_visibility_is_gray_no_double_count(self):
        p=layer(environment={"visibility":{"km":MOR_K,"convention":"mor_5_percent","source":"synthetic"},"pm25_ug_m3":100,"pm10_ug_m3":200,"relative_humidity_pct":70})
        beta,mode,_=layer_beta(p);np.testing.assert_allclose(beta,[1,1,1]);self.assertEqual(mode,"visibility_gray_total")
    def test_spectral_pm(self):
        p=layer(environment={"pm25_ug_m3":100,"pm10_ug_m3":200,"relative_humidity_pct":70})
        beta,_,_=layer_beta(p);self.assertGreater(beta[2],beta[1]);self.assertGreater(beta[1],beta[0])
    def test_no_depth_no_change(self):
        image=np.array([[[20,40,80],[201,2,4],[100,128,255]]],dtype=np.uint8)
        out,_=render_layered(image,np.zeros((1,3)),req(layer()))
        np.testing.assert_array_equal(out,image)
    def test_insufficient_coverage(self):
        with self.assertRaisesRegex(ValueError,"cover"):render_layered(self.rgb,self.depth,req(layer(end_distance_m=10)))
    def test_order_invalid(self):
        with self.assertRaises(ValidationError):req(layer(end_distance_m=200),layer(end_distance_m=100))
    def test_no_clear_reference(self):
        with self.assertRaises(ValidationError):req(layer(),reference_clear_attested=False)
    def test_bad_depth(self):
        with self.assertRaises(ValueError):render_layered(self.rgb,np.array([[0,1,float("nan")]]),req(layer()))
    def test_unbounded_only_last(self):
        with self.assertRaises(ValidationError):req(layer(),layer())
    def test_api(self):
        img=io.BytesIO();Image.fromarray(self.rgb).save(img,format="PNG");dep=io.BytesIO();np.save(dep,self.depth)
        config=req(layer())
        a,r=layered_tool(config,img.getvalue(),dep.getvalue());self.assertEqual(r["render"]["width"],3)
        with TestClient(app) as client:
            res=client.post("/v1/render-layered",data={"request_json":config.model_dump_json()},files={"photo":("x.png",img.getvalue(),"image/png"),"depth_npy":("d.npy",dep.getvalue(),"application/octet-stream")})
            self.assertEqual(res.status_code,200,res.text);self.assertIn("image_png_base64",res.json())
