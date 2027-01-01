"""Research approximation of layered radiative transfer, not a generative image filter."""
import numpy as np
from pydantic import Field, model_validator
from .models import InputModel, Environment, AerosolProfile, Positive, UnitInterval
from .physics import estimate
from .render import srgb_to_linear,linear_to_srgb
from .measured_optics import MeasuredOptics,spectral_beta,summarize

class Layer(InputModel):
    name: str = Field(min_length=1)
    end_distance_m: Positive | None = None
    environment: Environment
    profile: AerosolProfile = Field(default_factory=AerosolProfile)
    aerosol_angstrom_exponent: float = Field(ge=-1,le=4)
    exponent_source: str = Field(min_length=1)
    effective_airlight_srgb: tuple[UnitInterval,UnitInterval,UnitInterval]
    airlight_source: str = Field(min_length=1)

class ObservedOpticalLayer(InputModel):
    name: str = Field(min_length=1)
    end_distance_m: Positive | None = None
    measured_optics: MeasuredOptics
    effective_airlight_srgb: tuple[UnitInterval,UnitInterval,UnitInterval]
    airlight_source: str = Field(min_length=1)

class LayeredRequest(InputModel):
    layers: list[Layer | ObservedOpticalLayer] = Field(min_length=1,max_length=16)
    reference_clear_attested: bool
    reference_source: str = Field(min_length=1)
    depth_source: str = Field(min_length=1)
    @model_validator(mode="after")
    def validate_layers(self):
        if not self.reference_clear_attested: raise ValueError("Require a documented approximately haze-free reference; cannot invert lost scene detail.")
        ends=[l.end_distance_m for l in self.layers]
        if any(x is None for x in ends[:-1]): raise ValueError("Only the final layer can extend indefinitely.")
        finite=[x for x in ends if x is not None]
        if any(b<=a for a,b in zip(finite,finite[1:])): raise ValueError("Layer boundaries must increase from camera outward.")
        return self

# Nominal wavelength samples, not actual integration of camera spectral sensitivity.
WAVELENGTHS=np.array([650.0,550.0,450.0])

def layer_beta(layer):
    if isinstance(layer,ObservedOpticalLayer):
        m=layer.measured_optics
        info=summarize(m.observation)
        return spectral_beta(m,WAVELENGTHS),"direct_optical_"+m.spectral_mode,info
    result=estimate(layer.environment,layer.profile)
    if layer.environment.visibility is not None:
        # Visibility constrains total extinction, not composition. Conservative gray approximation.
        beta=np.full(3,result["extinction_km_inv"])
        mode="visibility_gray_total"
    else:
        t=result["pm_proxy_terms_km_inv"]
        aerosol=t["fine_scattering"]+t["fine_absorption"]+t["coarse_extinction"]
        beta=t["molecular"]*(WAVELENGTHS/550)**(-4)+aerosol*(WAVELENGTHS/550)**(-layer.aerosol_angstrom_exponent)+t["fog_extinction"]
        mode="pm_spectral_proxy"
    if not np.isfinite(beta).all() or (beta<0).any(): raise ValueError("Nonfinite spectral extinction.")
    return beta,mode,result

def render_layered(rgb, depth_m, request: LayeredRequest):
    rgb=np.asarray(rgb); d=np.asarray(depth_m,dtype=np.float64)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or rgb.shape[:2]!=d.shape or not d.size:
        raise ValueError("Match RGB uint8 image and nonempty H×W depth raster.")
    if not np.isfinite(d).all() or (d<0).any(): raise ValueError("Depth must be finite and nonnegative.")
    end=request.layers[-1].end_distance_m
    if end is not None and float(d.max())>end: raise ValueError("Finite layers do not cover full scene depth.")
    # Bounded image tiles avoid stacking dozens of H×W×3 arrays for large images.
    bounds=[];start=0.;layer_reports=[]
    for layer in request.layers:
        stop=layer.end_distance_m if layer.end_distance_m is not None else float(d.max())
        stop=max(start,stop)
        beta,mode,info=layer_beta(layer)
        bounds.append((start,stop,beta,srgb_to_linear(np.array(layer.effective_airlight_srgb))))
        item={"name":layer.name,"start_m":start,"end_m":layer.end_distance_m,"mode":mode,
              "extinction_rgb_km_inv":beta.tolist(),"airlight_srgb":layer.effective_airlight_srgb,
              "airlight_source":layer.airlight_source,"warnings":info["warnings"]}
        if isinstance(layer,ObservedOpticalLayer):
            item["measured_optics"]=layer.measured_optics.model_dump()
            item["optical_summary"]=info
        else:
            item.update(environment=info["environment"],exponent_source=layer.exponent_source,aerosol_angstrom_exponent=layer.aerosol_angstrom_exponent)
        layer_reports.append(item)
        start=stop
    out=np.empty_like(rgb);sum_t=np.zeros(3)
    for y in range(0,rgb.shape[0],128):
        block=d[y:y+128]; light=srgb_to_linear(rgb[y:y+128].astype(np.float64)/255)
        total_tau=np.zeros_like(light)
        # Far-to-near composition: each foreground slab attenuates all light from behind.
        for a,b,beta,air in reversed(bounds):
            length=np.maximum(0,np.minimum(block,b)-a)/1000
            tau=length[...,None]*beta
            T=np.exp(-tau)
            light=light*T+air*(-np.expm1(-tau))
            total_tau+=tau
        out[y:y+128]=np.rint(linear_to_srgb(light)*255).astype(np.uint8)
        sum_t+=np.exp(-total_tau).sum(axis=(0,1))
    report={"model_version":"0.7.0","mode":"layered_spectral_approximation","rgb_nominal_wavelengths_nm":WAVELENGTHS.tolist(),
            "mean_direct_transmission_rgb":(sum_t/d.size).tolist(),"layers":layer_reports,
            "reference_source":request.reference_source,"depth_source":request.depth_source,
            "warnings":["Approximate clear-reference radiance; reference haze is not removed.",
                        "Layers are user-specified along viewing rays, not a diagnosed plume or wind forecast.",
                        "RGB samples and Angstrom scaling approximate spectral extinction; PM proxy coefficients are uncalibrated.",
                        "Airlight is an effective supplied source function, not solved illumination or scattering phase function.",
                        "Supplied visibility uses gray total extinction; do not double-count PM or fog.",
                        "No real-world photo validation, multiple scattering, night lighting, or spectral camera response."]}
    return out,report
