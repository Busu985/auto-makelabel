"""Real-model integration check; automatic labels remain unreviewed."""
import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from shapely.geometry import Polygon

from makelabel.inference import Engine, ModelSettings
from makelabel.project import Project, atomic_json, read_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    (root / "artifacts").mkdir(exist_ok=True)
    project = Project(args.project) if (args.project / "project.json").is_file() else Project.create(args.images, args.project, ["stone"])
    settings = ModelSettings(yolo_path=str(root / "models/stone.pt"), sam_path=str(root / "models/sam_vit_b_01ec64.pth"))
    engine = Engine()
    report = {"settings": asdict(settings), "images": []}
    last_stage = None
    def progress(value):
        nonlocal last_stage
        if value["stage"] != last_stage or value["completed"] == value["total"]:
            print(value, flush=True)
        last_stage = value["stage"]
    for relative in project.images[:2]:
        existing = project.load(relative)
        path = project.image_path(relative)
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        image = read_image(path)
        started = time.perf_counter()
        if existing.get("processed"):
            print(f"Reuse existing annotations: {relative}", flush=True)
            annotations, warning = existing["annotations"], existing.get("warning", "")
        else:
            annotations, warning = engine.automatic(image, key, settings, len(project.classes), progress, Event())
        seconds = time.perf_counter() - started
        height, width = image.shape[:2]
        for annotation in annotations:
            annotation.validate(width, height, len(project.classes))
        if not existing.get("processed"):
            project.save(relative, annotations, width, height, reviewed=False, processed=True, warning=warning, expected_stamp=key[1:])
        overlay = image.copy()
        for annotation in annotations:
            contour = np.rint(annotation.points).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [contour], (155, 211, 30))
        overlay = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
        for annotation in annotations:
            cv2.polylines(overlay, [np.rint(annotation.points).astype(np.int32)], True, (180, 250, 90), 1)
        _, encoded = cv2.imencode(".png", overlay)
        encoded.tofile(str(root / "artifacts" / f"model-{len(report['images']) + 1}.png"))
        item = {"image": relative, "objects": len(annotations), "seconds": seconds if not existing.get("processed") else None, "reused": bool(existing.get("processed")), "warning": warning}
        if annotations:
            target = annotations[0]
            polygon = Polygon(target.points)
            point = polygon.representative_point()
            refined = engine.prompt(image, key, settings, target.class_id, [[point.x, point.y]], [1], list(polygon.bounds), progress, Event())
            for annotation in refined:
                annotation.validate(width, height, len(project.classes))
            item["sam_prompt_objects"] = len(refined)
        report["images"].append(item)
        print(item, flush=True)
    export = root / "artifacts" / ("model-smoke-dataset-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    report["export"] = project.export_dataset(export, reviewed_only=False, group_by_capture=True)
    from ultralytics.data.dataset import YOLODataset
    data = {"names": dict(enumerate(project.classes)), "nc": len(project.classes)}
    for split in ("train", "val"):
        dataset = YOLODataset(img_path=str(export / "images" / split), data=data, task="segment", imgsz=1024, batch_size=1, augment=False)
        sample = dataset[0]
        report[split + "_loader"] = {"images": len(dataset), "objects_in_first": len(sample["cls"]), "mask_shape": list(sample["masks"].shape)}
    atomic_json(root / "artifacts" / "model-verification.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
