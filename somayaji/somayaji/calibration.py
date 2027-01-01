"""Fit nonnegative proxy efficiencies with an episode-disjoint holdout."""
import itertools
import numpy as np
from .models import AerosolProfile
from .observations import Observation, quality_reason, utc
from .physics import MOR_K, CONTRAST_K

def _design(obs, profile):
    fine=obs.pm25_ug_m3
    coarse=obs.pm10_ug_m3-fine
    growth=max(1,(.60/(1-min(obs.relative_humidity_pct,90)/100))**profile.humidity_gamma)
    mult=1+profile.hygroscopic_scattering_fraction*(growth-1)
    return [fine*mult*.001, fine*.001, coarse*.001]

def _target(obs):
    return (MOR_K if obs.visibility_convention=="mor_5_percent" else CONTRAST_K)/obs.visibility_km

def _nnls_small(x,y):
    """Exact active-set enumeration for only 3 nonnegative coefficients."""
    best=np.zeros(x.shape[1]); error=float(y@y)
    for n in range(1,x.shape[1]+1):
        for subset in itertools.combinations(range(x.shape[1]),n):
            fitted, *_=np.linalg.lstsq(x[:,subset],y,rcond=None)
            if np.any(fitted < -1e-10): continue
            candidate=np.zeros(x.shape[1]); candidate[list(subset)]=np.maximum(0,fitted)
            loss=float(np.sum((x@candidate-y)**2))
            if loss<error: best,error=candidate,loss
    return best

def _metrics(x,y,c,molecular):
    predicted=x@c+molecular
    residual=predicted-y
    return {"count":len(y),"extinction_mae_km_inv":float(np.mean(np.abs(residual))),
            "extinction_bias_km_inv":float(np.mean(residual)),
            "mor_mae_km":float(np.mean(np.abs(MOR_K/predicted-MOR_K/y)))}

def calibrate(observations, profile=None, *, max_minutes=30, max_km=3):
    profile=profile or AerosolProfile()
    if not observations: raise ValueError("No observations supplied.")
    if len({o.observation_id for o in observations})!=len(observations): raise ValueError("Duplicate observation IDs.")
    if len({o.kind for o in observations})!=1: raise ValueError("Do not mix observed and synthetic records.")
    # Reject leakage before QC, by episode and UTC scene day.
    for group in (lambda o:o.episode_id,lambda o:utc(o.scene_time).date()):
        train={group(o) for o in observations if o.split=="train"}
        holdout={group(o) for o in observations if o.split=="holdout"}
        if train&holdout: raise ValueError("Train/holdout leakage: shared episode or UTC date.")
    accepted=[]; rejected=[]
    for o in observations:
        reason=quality_reason(o,max_minutes,max_km)
        if reason: rejected.append({"observation_id":o.observation_id,"reason":reason})
        else: accepted.append(o)
    train=[o for o in accepted if o.split=="train"]; hold=[o for o in accepted if o.split=="holdout"]
    if len(train)<8 or len(hold)<4 or len({o.episode_id for o in train})<2 or len({o.episode_id for o in hold})<2:
        raise ValueError("After quality checks require at least 8 train and 4 holdout rows, each with at least 2 distinct episodes.")
    x=np.array([_design(o,profile) for o in train]); y=np.array([_target(o) for o in train])
    hx=np.array([_design(o,profile) for o in hold]); hy=np.array([_target(o) for o in hold])
    scale=np.linalg.norm(x,axis=0)
    if np.any(scale==0) or np.linalg.matrix_rank(x)<3 or np.linalg.cond(x/scale)>1000:
        raise ValueError("Insufficient independently varying aerosol/humidity conditions to identify coefficients.")
    m=profile.molecular_extinction_km_inv
    fitted=_nnls_small(x,y-m)
    baseline=np.array([profile.fine_scattering_m2_g,profile.fine_absorption_m2_g,profile.coarse_extinction_m2_g])
    new=profile.model_copy(update=dict(zip(("fine_scattering_m2_g","fine_absorption_m2_g","coarse_extinction_m2_g"),map(float,fitted))))
    return {"dataset_kind":observations[0].kind,"fitted_profile":new.model_dump(),"train_metrics":_metrics(x,y,fitted,m),
            "holdout_metrics":_metrics(hx,hy,fitted,m),"holdout_baseline_metrics":_metrics(hx,hy,baseline,m),"rejected":rejected,
            "acceptance_gate":"not assessed; scientific thresholds must be predeclared and evaluated on additional independent observations",
            "warnings":["Synthetic results are not physical validation." if observations[0].kind=="synthetic" else "Small sample fit is exploratory and may not generalize.",
                        "Fixed humidity curve; excluded fog, precipitation and RH>=90%.", "No uncertainty intervals or image validation."]}
