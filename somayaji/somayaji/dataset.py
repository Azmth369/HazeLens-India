"""Dataset intake gate: provenance, reproducible bytes, matching and leakage checks."""
from pathlib import Path
from hashlib import sha256
from typing import Literal
from pydantic import Field, model_validator
from PIL import Image
from .models import InputModel
from .observations import Observation, utc, quality_reason, distance_km

class Artifact(InputModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source: str = Field(min_length=1)
    permission: Literal["owned","licensed","explicit_permission","synthetic","unverified"]
    permission_reference: str = Field(min_length=1)
    usage: Literal["research_only","research_and_product","unverified"]

class Photo(InputModel):
    photo_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    scene_id: str = Field(min_length=1)
    captured_at: str
    latitude: float = Field(ge=-90,le=90)
    longitude: float = Field(ge=-180,le=180)
    image: Artifact
    exposure_and_illumination: str = Field(min_length=1)
    @model_validator(mode="after")
    def time(self):
        utc(self.captured_at)
        return self

class Pair(InputModel):
    pair_id: str = Field(min_length=1)
    reference: Photo
    target: Photo
    observation: Observation
    alignment_checked: bool
    comparable_lighting_checked: bool
    mask: Artifact | None = None
    depth: Artifact | None = None

class Manifest(InputModel):
    dataset_id: str = Field(min_length=1)
    kind: Literal["observed","synthetic"]
    pairs: list[Pair]
    public_redistribution_allowed: bool = False

def _artifact(root, artifact, kind, *, image=False):
    if artifact.permission=="unverified" or artifact.usage=="unverified":
        raise ValueError("Permission/use conditions unverified.")
    if (artifact.permission=="synthetic") != (kind=="synthetic"):
        raise ValueError("Synthetic and observed artifacts cannot be mixed.")
    p=(root/artifact.path).resolve()
    if not p.is_relative_to(root) or Path(artifact.path).is_absolute():
        raise ValueError("Artifact path escapes dataset directory.")
    if not p.is_file() or p.stat().st_size>64_000_000:
        raise ValueError("Artifact missing or exceeds size bound.")
    h=sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    if h.hexdigest()!=artifact.sha256: raise ValueError("Artifact hash mismatch.")
    if image:
        with Image.open(p) as im:
            if im.mode!="RGB" or im.width*im.height>12_000_000 or im.getexif().get(274,1)!=1:
                raise ValueError("Require normalized sRGB RGB image <=12 MP.")
            dims=im.size;im.load()
            return dims

def audit(manifest: Manifest, root: str | Path):
    root=Path(root).resolve()
    if not root.is_dir(): raise ValueError("Dataset root missing.")
    if len({p.pair_id for p in manifest.pairs})!=len(manifest.pairs):
        raise ValueError("Duplicate pair IDs.")
    # Holdouts cannot share target image identity, observation, episode, target day or reference scene.
    # This v0.4 gate evaluates generalization across distinct scene IDs.
    for label,key in [
        ("observation",lambda p:[p.observation.observation_id]),
        ("episode",lambda p:[p.observation.episode_id]),
        ("capture date",lambda p:[utc(p.target.captured_at).date()]),
        ("scene",lambda p:[p.target.scene_id]),
        ("image bytes",lambda p:[p.reference.image.sha256,p.target.image.sha256])]:
        train={v for p in manifest.pairs if p.observation.split=="train" for v in key(p)}
        hold={v for p in manifest.pairs if p.observation.split=="holdout" for v in key(p)}
        if train&hold: raise ValueError(f"Train/holdout leakage: shared {label}.")
    accepted=[]; rejected=[]
    for p in manifest.pairs:
        try:
            if p.observation.kind!=manifest.kind: raise ValueError("Observation type mismatch.")
            if p.reference.camera_id!=p.target.camera_id or p.reference.scene_id!=p.target.scene_id: raise ValueError("Not a fixed-camera pair.")
            if p.reference.image.sha256==p.target.image.sha256: raise ValueError("Identical reference and target image bytes.")
            if not p.alignment_checked or not p.comparable_lighting_checked: raise ValueError("Image comparability not checked.")
            if abs((utc(p.target.captured_at)-utc(p.observation.scene_time)).total_seconds())>1: raise ValueError("Target capture timestamp mismatches observation record.")
            if distance_km(p.target.latitude,p.target.longitude,p.observation.scene_lat,p.observation.scene_lon)>.05: raise ValueError("Target location mismatches observation scene.")
            if distance_km(p.target.latitude,p.target.longitude,p.reference.latitude,p.reference.longitude)>.05: raise ValueError("Camera positions mismatch.")
            reason=quality_reason(p.observation)
            if reason: raise ValueError(reason)
            a=_artifact(root,p.reference.image,manifest.kind,image=True)
            b=_artifact(root,p.target.image,manifest.kind,image=True)
            if a!=b: raise ValueError("Image dimensions differ.")
            for asset in (p.mask,p.depth):
                if asset: _artifact(root,asset,manifest.kind)
            accepted.append(p.pair_id)
        except (ValueError,OSError,Image.DecompressionBombError) as exc:
            rejected.append({"pair_id":p.pair_id,"reason":str(exc)})
    return {"dataset_id":manifest.dataset_id,"kind":manifest.kind,"accepted_ids":accepted,"rejected":rejected,
            "count":len(accepted),"ready_for_empirical_evaluation":manifest.kind=="observed" and bool(accepted) and not rejected and {p.observation.split for p in manifest.pairs}=={"train","holdout"},
            "public_redistribution_allowed":manifest.public_redistribution_allowed,
            "warnings":["Permission and comparison attestations are not independently verified.", "Image/depth masks need separate geometry validation.", "Readiness is intake only, not scientific validation."] }
