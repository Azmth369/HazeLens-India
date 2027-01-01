import argparse
import json
from pathlib import Path
from .agent import estimate_tool, render_tool
from .models import EstimateRequest, RenderRequest

def main():
    parser = argparse.ArgumentParser(description="Somayaji research-stage tools")
    subs = parser.add_subparsers(dest="command", required=True)
    est = subs.add_parser("estimate")
    est.add_argument("request", type=Path)
    ren = subs.add_parser("render")
    for name in ("request", "photo", "depth", "output", "report"):
        ren.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "estimate":
            print(json.dumps(estimate_tool(EstimateRequest.model_validate_json(args.request.read_text())), indent=2))
        else:
            request = RenderRequest.model_validate_json(args.request.read_text())
            image, report = render_tool(request, args.photo.read_bytes(), args.depth.read_bytes())
            args.output.write_bytes(image)
            args.report.write_text(json.dumps(report, indent=2)+"\n")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Somayaji: {exc}\n")

if __name__ == "__main__":
    main()
