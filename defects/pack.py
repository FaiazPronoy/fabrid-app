import argparse
import json
import shutil
import sys
from pathlib import Path

from defects import examples, imageio, settings, verify
from defects.checkpoint import class_names
from defects.models import weights_path
from defects.registry import find

ROOT = Path(__file__).resolve().parents[1]
MIN_SCORE = 0.05


def entry(found: dict) -> dict:
    label = class_names([found["class_name"]])[0]
    return {
        "label": label,
        "score": float(found["confidence"]),
        "box": [float(v) for v in found["box_xyxy"]],
        "mask_area": int(found["area_pixels"]),
    }


def build(source: Path, key: str, root: Path = ROOT, folder: Path | None = None) -> Path:
    spec = find(key)
    weights = weights_path(spec, root, folder)
    sys.path.insert(0, str(Path(source).resolve()))
    from fabrid_inference import FabriDDetector

    detector = FabriDDetector(str(weights), device="cpu", score_threshold=MIN_SCORE)
    pack = root / "reference" / key
    (pack / "images").mkdir(parents=True, exist_ok=True)
    images = []
    for path in examples.listing(root / "reference"):
        _, work = imageio.prepare(path, spec.settings["imgsz"])
        height, width = work.shape[:2]
        found = [entry(item) for item in detector.predict_rgb(work)]
        if (pack / "images" / path.name).resolve() != path.resolve():
            shutil.copyfile(path, pack / "images" / path.name)
        images.append({"file": path.name, "width": width, "height": height, "detections": found})
    data = {
        "model_key": key,
        "weights_sha256": verify.sha256(weights),
        "min_score": MIN_SCORE,
        "made_by": "the training bundle's own fabrid_inference.py on CPU",
        "images": images,
    }
    listing = pack / "detections.json"
    listing.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return listing


def main() -> int:
    parser = argparse.ArgumentParser(description="Make a reference pack from a model's own code")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--key", default="fabrid_hybrid")
    parser.add_argument("--root", type=Path, default=ROOT)
    settings.add_folders(parser)
    args = parser.parse_args()
    folder, _ = settings.folders(args, args.root)
    print(f"wrote {build(args.source, args.key, args.root, folder)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
