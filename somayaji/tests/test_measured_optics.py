import json,unittest
from pathlib import Path
import numpy as np
from pydantic import ValidationError
from somayaji.measured_optics import OpticalObservation,MeasuredOptics,summarize,spectral_beta
from somayaji.layered import LayeredRequest,ObservedOpticalLayer,render_layered
from somayaji.render import render_rgb

def records():
    return [OpticalObservation.model_validate(r) for r in json.loads(Path('examples/delhi_published_optical_means.json').read_text())]

class Measured(unittest.TestCase):
    def test_reported_benchmark_conversion(self):
        winter=records()[2];r=summarize(winter)
        self.assertAlmostEqual(r["aerosol_extinction_km_inv"],.75524)
        self.assertAlmostEqual(r["direct_aerosol_transmission"][2]["transmission"],np.exp(-.75524))
    def test_tiwari_reported_mean(self):
        self.assertAlmostEqual(summarize(records()[4])["aerosol_extinction_km_inv"],1.11331)
    def test_gray(self):
        m=MeasuredOptics(observation=records()[2],spectral_mode="gray_from_reported_coefficients")
        np.testing.assert_allclose(spectral_beta(m,[650,550,450]),[.75524]*3)
    def test_unknown_wavelength_cannot_extrapolate(self):
        with self.assertRaises(ValidationError):
            MeasuredOptics(observation=records()[2],spectral_mode="separate_power_laws",scattering_angstrom_exponent=1.5,absorption_angstrom_exponent=1,exponent_source="example")
    def test_measured_wavelength_identity(self):
        m=MeasuredOptics(observation=records()[4],spectral_mode="separate_power_laws",scattering_angstrom_exponent=1.5,absorption_angstrom_exponent=1,exponent_source="synthetic")
        beta=spectral_beta(m,[650,500,450]);self.assertAlmostEqual(beta[1],1.11331);self.assertGreater(beta[2],beta[0])
    def test_spectral_requires_source(self):
        with self.assertRaises(ValidationError):
            MeasuredOptics(observation=records()[4],spectral_mode="separate_power_laws",scattering_angstrom_exponent=1.5,absorption_angstrom_exponent=1)
    def test_fog_source_required(self):
        with self.assertRaises(ValidationError):MeasuredOptics(observation=records()[2],spectral_mode="gray_from_reported_coefficients",additional_fog_extinction_km_inv=2)
    def test_background_explicit(self):
        m=MeasuredOptics(observation=records()[2],spectral_mode="gray_from_reported_coefficients",additional_molecular_extinction_550_km_inv=.01,molecular_source="hypothetical")
        self.assertAlmostEqual(spectral_beta(m,[550])[0],.76524)
    def test_layer_render_identical_to_gray(self):
        m=MeasuredOptics(observation=records()[2],spectral_mode="gray_from_reported_coefficients")
        layer=ObservedOpticalLayer(name="historical mean hypothetical path",measured_optics=m,effective_airlight_srgb=(1.,1.,1.),airlight_source="hypothetical")
        r=LayeredRequest(layers=[layer],reference_clear_attested=True,reference_source="synthetic",depth_source="synthetic")
        rgb=np.zeros((1,3,3),dtype=np.uint8);dist=np.array([[0,500,1000]])
        img,meta=render_layered(rgb,dist,LayeredRequest.model_validate_json(r.model_dump_json()))
        np.testing.assert_array_equal(img,render_rgb(rgb,dist,.75524,0,(1,1,1)))
        self.assertEqual(meta["layers"][0]["measured_optics"]["observation"]["statistic"],"published_period_mean")
    def test_invalid_distance(self):
        with self.assertRaises(ValueError):summarize(records()[0],[-1])
