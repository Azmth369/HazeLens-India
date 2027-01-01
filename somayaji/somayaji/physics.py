"""Transparent first-order optics. No trained aerosol model or claimed calibration."""
import math
from .models import Environment, AerosolProfile

MOR_K = -math.log(0.05)
CONTRAST_K = -math.log(0.02)

def particle_terms(e: Environment, p: AerosolProfile):
    if e.pm25_ug_m3 is None or e.pm10_ug_m3 is None or e.relative_humidity_pct is None:
        return None
    # Approximate growth, normalized to dry-reference 40% RH and capped at 90%.
    rh = min(e.relative_humidity_pct, 90.0) / 100
    growth = max(1.0, (0.60 / (1.0-rh)) ** p.humidity_gamma)
    scatter_multiplier = 1 + p.hygroscopic_scattering_fraction * (growth - 1)
    fine = e.pm25_ug_m3
    coarse = e.pm10_ug_m3 - fine
    # m²/g * µg/m³ = 10^-6 m^-1 = 10^-3 km^-1
    return {
        "molecular": p.molecular_extinction_km_inv,
        "fine_scattering": fine * p.fine_scattering_m2_g * scatter_multiplier * 0.001,
        "fine_absorption": fine * p.fine_absorption_m2_g * 0.001,
        "coarse_extinction": coarse * p.coarse_extinction_m2_g * 0.001,
        "fog_extinction": (1.5 * e.fog.liquid_water_g_m3 / e.fog.effective_radius_um * 1000) if e.fog else 0.0,
    }

def estimate(e: Environment, p: AerosolProfile):
    warnings = ["Research prototype: not calibrated against matched Indian imagery.",
                "Uniform atmosphere, broadband extinction and constant illumination assumed."]
    terms = particle_terms(e, p)
    if e.relative_humidity_pct is not None and e.relative_humidity_pct >= 90:
        warnings.append("Humidity growth capped at 90%; saturation and fog cannot be inferred from RH alone.")
    if e.fog is None:
        warnings.append("No fog liquid-water measurement supplied; PM-only estimate excludes fog droplets.")
    if e.wind_speed_m_s is not None or e.wind_direction_deg is not None or e.temperature_c is not None:
        warnings.append("Wind and temperature retained as context; no dispersion forecasting model implemented.")
    if e.visibility:
        k = MOR_K if e.visibility.convention == "mor_5_percent" else CONTRAST_K
        beta = k / e.visibility.km
        mode = "visibility_constrained"
        sensitivity = None
        warnings.append("Supplied visibility constrains total extinction; do not add particulate/fog extinction again. Measurement uncertainty and spatial representativeness are not quantified.")
    else:
        beta = sum(terms.values())
        mode = "uncalibrated_pm_proxy"
        # Parameter perturbations are illustrative sensitivity limits, not statistical intervals.
        fixed = terms["molecular"] + terms["fog_extinction"]
        aerosol = beta - fixed
        sensitivity = {"extinction_km_inv_low": fixed + 0.5*aerosol,
                       "extinction_km_inv_high": fixed + 2.0*aerosol,
                       "description": "Illustrative 0.5x–2x particulate-extinction sensitivity, not a confidence interval."}
        warnings.append("PM mass alone does not determine optical properties; aerosol coefficients and humidity response are illustrative priors.")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("Extinction must be finite and positive.")
    if terms is not None and not all(math.isfinite(v) for v in terms.values()):
        raise ValueError("Particulate extinction calculation overflowed.")
    return {
        "model_version": "0.4.0",
        "mode": mode,
        "extinction_km_inv": beta,
        "meteorological_optical_range_km": MOR_K / beta,
        "contrast_2_percent_range_km": CONTRAST_K / beta,
        "pm_proxy_terms_km_inv": terms,
        "sensitivity": sensitivity,
        "profile": p.model_dump(),
        "environment": e.model_dump(),
        "warnings": warnings,
    }
