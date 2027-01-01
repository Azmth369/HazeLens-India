"""Episode-separated optical fitting, conformal residual ranges, and explicit gate."""
import math
import numpy as np
from pydantic import Field
from .models import InputModel, AerosolProfile, Positive, UnitInterval
from .observations import Observation, quality_reason, utc
from .calibration import _design,_target,_nnls_small,_metrics
from .physics import MOR_K

class CalibrationPlan(InputModel):
    calibration_episode_ids: list[str] = Field(min_length=1)
    interval_coverage: float = Field(gt=0, lt=1)
    max_holdout_extinction_mae_km_inv: Positive
    max_holdout_mor_mae_km: Positive
    min_holdout_episode_coverage: UnitInterval
    min_holdout_episodes: int = Field(ge=2)
    threshold_rationale: str = Field(min_length=1)

def calibrated_evaluation(observations: list[Observation], plan: CalibrationPlan, profile=None):
    profile=profile or AerosolProfile()
    if not observations or len({o.kind for o in observations})!=1:
        raise ValueError("Use nonempty observed-only or synthetic-only observations.")
    if len({o.observation_id for o in observations})!=len(observations): raise ValueError("Duplicate observation IDs.")
    ids=set(plan.calibration_episode_ids)
    if len(ids)!=len(plan.calibration_episode_ids): raise ValueError("Duplicate calibration episode IDs.")
    def group(o):
        if o.split=="holdout":
            if o.episode_id in ids: raise ValueError("Calibration/holdout episode leakage.")
            return "test"
        return "calibration" if o.episode_id in ids else "fit"
    ownership={}
    for o in observations:
        g=group(o)
        for key in (("episode",o.episode_id),("utc_date",str(utc(o.scene_time).date()))):
            if key in ownership and ownership[key]!=g: raise ValueError("Cross-partition episode/date leakage.")
            ownership[key]=g
    if not ids.issubset({o.episode_id for o in observations}): raise ValueError("Unknown calibration episode IDs.")
    accepted={x:[] for x in ("fit","calibration","test")}; rejected=[]
    for o in observations:
        why=quality_reason(o)
        if why: rejected.append({"observation_id":o.observation_id,"reason":why})
        else: accepted[group(o)].append(o)
    fit,cal,test=[accepted[x] for x in ("fit","calibration","test")]
    if len(fit)<8 or len({o.episode_id for o in fit})<2 or len({o.episode_id for o in test})<plan.min_holdout_episodes:
        raise ValueError("Insufficient fit or holdout episodes after quality checks.")
    if not cal: raise ValueError("No usable calibration observations.")
    def xy(rows):
        return np.array([_design(o,profile) for o in rows]),np.array([_target(o) for o in rows])
    x,y=xy(fit);cx,cy=xy(cal);tx,ty=xy(test)
    scale=np.linalg.norm(x,axis=0)
    if np.any(scale==0) or np.linalg.matrix_rank(x)<3 or np.linalg.cond(x/scale)>1000: raise ValueError("Unidentifiable fit design.")
    mol=profile.molecular_extinction_km_inv
    coefficients=_nnls_small(x,y-mol)
    # Episode-level max residual is the calibration score; no test data used in it.
    scores={}
    for o,res in zip(cal,np.abs(cx@coefficients+mol-cy)):
        scores[o.episode_id]=max(scores.get(o.episode_id,0),float(res))
    n=len(scores)
    rank=math.ceil((n+1)*plan.interval_coverage)
    if rank>n: raise ValueError("Too few independent calibration episodes for requested coverage.")
    radius=sorted(scores.values())[rank-1]
    predicted=tx@coefficients+mol
    episode_covered={}
    points=[]; lo_feature=np.min(x,axis=0);hi_feature=np.max(x,axis=0)
    for o,features,beta,truth in zip(test,tx,predicted,ty):
        lower=max(0.0,float(beta)-radius);upper=float(beta)+radius
        covered=bool(lower<=truth<=upper)
        episode_covered[o.episode_id]=episode_covered.get(o.episode_id,True) and covered
        points.append({"observation_id":o.observation_id,"prediction_km_inv":float(beta),"observed_km_inv":float(truth),"range_km_inv":[lower,upper],"mor_range_km":[MOR_K/upper,MOR_K/lower if lower>0 else None],"inside_fit_feature_box":bool(np.all(features>=lo_feature)&np.all(features<=hi_feature)),"covered":covered})
    metrics=_metrics(tx,ty,coefficients,mol)
    baseline=np.array([profile.fine_scattering_m2_g,profile.fine_absorption_m2_g,profile.coarse_extinction_m2_g])
    baseline_metrics=_metrics(tx,ty,baseline,mol)
    coverage=sum(episode_covered.values())/len(episode_covered)
    criteria={"extinction_mae":metrics["extinction_mae_km_inv"]<=plan.max_holdout_extinction_mae_km_inv,
              "mor_mae":metrics["mor_mae_km"]<=plan.max_holdout_mor_mae_km,
              "episode_coverage":coverage>=plan.min_holdout_episode_coverage,
              "all_test_inside_feature_box":all(p["inside_fit_feature_box"] for p in points)}
    kind=observations[0].kind
    return {"dataset_kind":kind,"coefficients_m2_g":dict(zip(("fine_scattering","fine_absorption","coarse_extinction"),map(float,coefficients))),
            "episode_counts":{k:len({o.episode_id for o in rows}) for k,rows in accepted.items()},"calibration_radius_km_inv":radius,
            "nominal_episode_coverage":plan.interval_coverage,"observed_holdout_episode_coverage":coverage,"holdout_metrics":metrics,
            "holdout_baseline_metrics":baseline_metrics,"holdout_predictions":points,"criteria":criteria,
            "optical_gate_passed":kind=="observed" and all(criteria.values()),"scientific_validation_complete":False,
            "threshold_rationale":plan.threshold_rationale,"rejected":rejected,
            "warnings":["Synthetic output can never pass the observed-data optical gate.","Episode ranges need exchangeability of future episodes; temporal or regional drift may invalidate coverage.",
                        "Optical gate does not validate photographs, depth, location-specific coefficients or production readiness."]}
