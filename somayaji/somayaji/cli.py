import argparse
import json
import numpy as np
from PIL import Image
from pathlib import Path
from .agent import estimate_tool, render_tool, layered_tool
from .layered import LayeredRequest
from .measured_optics import OpticalObservation,summarize
from .models import EstimateRequest, RenderRequest
from .providers import from_open_meteo
from .observations import Observation
from .calibration import calibrate
from .scene import DepthCalibration, calibrate_depth
from .depth_model import predict_depth_local
from .image_validation import PairMetadata, compare_pair
from .dataset import Manifest, audit
from .uncertainty import CalibrationPlan, calibrated_evaluation

def main():
    parser = argparse.ArgumentParser(description="Somayaji research-stage tools")
    subs = parser.add_subparsers(dest="command", required=True)
    est = subs.add_parser("estimate")
    est.add_argument("request", type=Path)
    ren = subs.add_parser("render")
    for name in ("request", "photo", "depth", "output", "report"):
        ren.add_argument(name, type=Path)
    snap = subs.add_parser("snapshot")
    snap.add_argument("air", type=Path)
    snap.add_argument("weather", type=Path)
    snap.add_argument("timestamp")
    snap.add_argument("latitude", type=float)
    snap.add_argument("longitude", type=float)
    cal = subs.add_parser("calibrate")
    cal.add_argument("observations", type=Path)
    dep = subs.add_parser("depth-predict")
    for key in ("photo","model_dir","output"):
        dep.add_argument(key,type=Path)
    scene = subs.add_parser("depth-calibrate")
    for key in ("config","raw_depth","output","report"):
        scene.add_argument(key,type=Path)
    scene.add_argument("--sky-mask",type=Path)
    pair = subs.add_parser("compare-pair")
    for key in ("metadata","reference","simulation","observed","mask"):
        pair.add_argument(key,type=Path)
    ds = subs.add_parser('audit-dataset')
    ds.add_argument('manifest',type=Path)
    ds.add_argument('root',type=Path)
    unc = subs.add_parser('evaluate-calibration')
    unc.add_argument('observations',type=Path)
    unc.add_argument('plan',type=Path)
    lay = subs.add_parser('render-layered')
    for name in ('request','photo','depth','output','report'):
        lay.add_argument(name,type=Path)
    optics = subs.add_parser("optical-benchmark")
    optics.add_argument("observations",type=Path)
    args = parser.parse_args()
    try:
        if args.command == "estimate":
            print(json.dumps(estimate_tool(EstimateRequest.model_validate_json(args.request.read_text())), indent=2))
        elif args.command == "audit-dataset":
            print(json.dumps(audit(Manifest.model_validate_json(args.manifest.read_text()),args.root),indent=2))
        elif args.command == "evaluate-calibration":
            rows=[Observation.model_validate(r) for r in json.loads(args.observations.read_text())]
            print(json.dumps(calibrated_evaluation(rows,CalibrationPlan.model_validate_json(args.plan.read_text())),indent=2))
        elif args.command == "render-layered":
            im,rep=layered_tool(LayeredRequest.model_validate_json(args.request.read_text()),args.photo.read_bytes(),args.depth.read_bytes())
            args.output.write_bytes(im)
            args.report.write_text(json.dumps(rep,indent=2)+"\n")
        elif args.command == "optical-benchmark":
            rows=[OpticalObservation.model_validate(r) for r in json.loads(args.observations.read_text())]
            print(json.dumps([summarize(r) for r in rows],indent=2))
        elif args.command == "snapshot":
            print(json.dumps(from_open_meteo(json.loads(args.air.read_text()),json.loads(args.weather.read_text()),args.timestamp,args.latitude,args.longitude),indent=2))
        elif args.command == "calibrate":
            rows = [Observation.model_validate(r) for r in json.loads(args.observations.read_text())]
            print(json.dumps(calibrate(rows),indent=2))
        elif args.command == "depth-predict":
            np.save(args.output,predict_depth_local(args.photo,args.model_dir))
        elif args.command == "depth-calibrate":
            config=DepthCalibration.model_validate_json(args.config.read_text())
            raw=np.load(args.raw_depth,allow_pickle=False)
            sky=np.load(args.sky_mask,allow_pickle=False) if args.sky_mask else None
            depth,report=calibrate_depth(raw,config,sky)
            np.save(args.output,depth)
            args.report.write_text(json.dumps(report,indent=2)+"\n")
        elif args.command == "compare-pair":
            meta=PairMetadata.model_validate_json(args.metadata.read_text())
            def load_rgb(path):
                with Image.open(path) as image:
                    if image.mode!="RGB": raise ValueError("Image must be RGB.")
                    if image.getexif().get(274,1)!=1: raise ValueError("Normalize image orientation.")
                    return np.array(image)
            print(json.dumps(compare_pair(load_rgb(args.reference),load_rgb(args.simulation),load_rgb(args.observed),np.load(args.mask,allow_pickle=False),meta),indent=2))
        else:
            request = RenderRequest.model_validate_json(args.request.read_text())
            image, report = render_tool(request, args.photo.read_bytes(), args.depth.read_bytes())
            args.output.write_bytes(image)
            args.report.write_text(json.dumps(report, indent=2)+"\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Somayaji: {exc}\n")

if __name__ == "__main__":
    main()
