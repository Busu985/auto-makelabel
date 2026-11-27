from __future__ import annotations

import importlib
import importlib.util
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock

import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from .domain import Annotation

logger = logging.getLogger(__name__)


@dataclass
class ModelSettings:
    yolo_path: str = ""
    sam_path: str = ""
    sam_type: str = "vit_b"
    device: str = "auto"
    confidence: float = 0.35
    inference_size: int = 1024
    tile_size: int = 1024
    overlap_ratio: float = 0.25
    mask_iou_threshold: float = 0.55
    max_detections_per_tile: int = 500
    max_regions: int = 256
    max_review_rounds: int = 2
    sam_batch: int = 8
    box_expand_ratio: float = 0.03
    backend_factory: str = ""

    def validate(self):
        if not 0 < self.confidence <= 1 or not 0 <= self.overlap_ratio <= 0.75:
            raise ValueError("置信度或重叠比例超出范围")
        if self.tile_size < 128 or self.inference_size < 128 or self.inference_size % 32:
            raise ValueError("切块尺寸至少 128，推理尺寸须为 32 的倍数")
        if not 0 < self.mask_iou_threshold <= 1 or self.max_regions < 1:
            raise ValueError("去重阈值或区域预算无效")
        if self.sam_batch < 1 or self.max_detections_per_tile < 1 or self.max_review_rounds < 0:
            raise ValueError("推理数量配置无效")


def windows(width: int, height: int, size: int, overlap: float, origin=(0, 0)) -> list[tuple]:
    """Cover the right/bottom edges, including images smaller than one tile."""
    def positions(length):
        if length <= size:
            return [0]
        step = max(1, round(size * (1 - overlap)))
        return sorted(set(range(0, length - size + 1, step)) | {length - size})
    ox, oy = origin
    return [(ox + x, oy + y, ox + min(x + size, width), oy + min(y + size, height))
            for y in positions(height) for x in positions(width)]


@dataclass
class Candidate:
    box: np.ndarray  # x1,y1,x2,y2,confidence,class
    polygon: Polygon
    partial: bool
    scale: float


def select_candidates(candidates: list[Candidate], threshold: float) -> list[Candidate]:
    """Deduplicate by actual contour overlap, retaining separate adjacent stones."""
    ordered = sorted(candidates, key=lambda c: (not c.partial, c.scale, float(c.box[4])), reverse=True)
    if not ordered:
        return []
    tree = STRtree([c.polygon for c in ordered])
    active = set()
    selected = []
    for index, candidate in enumerate(ordered):
        duplicate = False
        for other_index in tree.query(candidate.polygon):
            if int(other_index) not in active:
                continue
            other = ordered[other_index]
            if candidate.box[5] != other.box[5]:
                continue
            intersection = candidate.polygon.intersection(other.polygon).area
            union = candidate.polygon.area + other.polygon.area - intersection
            same = union > 0 and intersection / union >= threshold
            explained_partial = candidate.partial and intersection >= 0.75 * candidate.polygon.area
            if same or explained_partial:
                duplicate = True
                break
        if not duplicate:
            active.add(index)
            selected.append(candidate)
    return selected


class TiledDetector:
    """Public Ultralytics adapter implementing Issue #2's tiling/review contract.

    This is a complete local implementation, not the missing optimized decoder
    pasted in the issue. No SAM masks are inferred from YOLO preview images.
    """

    def __init__(self, model, device):
        if model.task != "segment":
            raise ValueError("请选择 YOLO 实例分割（segment）模型")
        self.model, self.device = model, device

    def predict(self, image, config: ModelSettings, report, cancelled):
        height, width = image.shape[:2]
        full = (0, 0, width, height)
        seen, candidates = set(), []

        def scan(initial, stage):
            queue = list(dict.fromkeys(initial))
            queued = set(queue)
            count = 0
            while count < len(queue):
                if cancelled():
                    raise InterruptedError("推理已取消")
                window = queue[count]
                count += 1
                if window in seen:
                    continue
                if len(seen) >= config.max_regions:
                    raise RuntimeError("识别区域达到预算上限，请增大切块尺寸或 max_regions 后重试")
                seen.add(window)
                x1, y1, x2, y2 = window
                report({"stage": stage, "completed": count - 1, "total": len(queue)})
                result = self.model.predict(
                    image[y1:y2, x1:x2], conf=config.confidence, iou=0.7,
                    imgsz=config.inference_size, max_det=config.max_detections_per_tile,
                    device=self.device, verbose=False, save=False, retina_masks=False,
                )[0]
                boxes = result.boxes.data.detach().cpu().numpy()
                if len(boxes) and result.masks is None:
                    raise RuntimeError("分割模型未返回轮廓，无法完成切块去重")
                polygons = result.masks.xy if result.masks is not None else []
                if len(boxes) != len(polygons):
                    raise RuntimeError("YOLO 框与轮廓数量不一致")
                for box, points in zip(boxes, polygons):
                    points = np.asarray(points, dtype=np.float64)
                    if len(points) < 3:
                        continue
                    edge = 4
                    partial = ((x1 > 0 and points[:, 0].min() <= edge)
                               or (y1 > 0 and points[:, 1].min() <= edge)
                               or (x2 < width and points[:, 0].max() >= x2 - x1 - edge)
                               or (y2 < height and points[:, 1].max() >= y2 - y1 - edge))
                    points += [x1, y1]
                    polygon = Polygon(points)
                    if not polygon.is_valid:
                        polygon = polygon.buffer(0)
                    if polygon.is_empty or polygon.area < 1:
                        continue
                    global_box = box[:6].copy()
                    global_box[:4] += [x1, y1, x1, y1]
                    candidates.append(Candidate(global_box, polygon, bool(partial), config.inference_size / max(x2-x1, y2-y1)))
                saturated = len(boxes) >= config.max_detections_per_tile
                del result, polygons
                if saturated:
                    size = math.ceil(max(x2-x1, y2-y1) / 2)
                    if size < 128:
                        raise RuntimeError("局部石头数量达到检测上限，请增大 max_detections_per_tile")
                    for child in windows(x2-x1, y2-y1, size, config.overlap_ratio, (x1, y1)):
                        if child not in seen and child not in queued:
                            queue.append(child)
                            queued.add(child)
                report({"stage": stage, "completed": count, "total": len(queue)})

        scan([full], "overview")
        scan(windows(width, height, config.tile_size, config.overlap_ratio), "tiles")
        selected = select_candidates(candidates, config.mask_iou_threshold)
        for round_index in range(config.max_review_rounds):
            pending = [c for c in selected if c.partial]
            if not pending:
                break
            review = []
            for candidate in pending:
                x1, y1, x2, y2 = candidate.box[:4]
                size_x = min(width, max(min(512, config.tile_size), math.ceil((x2-x1) * (1.8 + round_index))))
                size_y = min(height, max(min(512, config.tile_size), math.ceil((y2-y1) * (1.8 + round_index))))
                left = max(0, min(width-size_x, int((x1+x2-size_x) / 2)))
                top = max(0, min(height-size_y, int((y1+y2-size_y) / 2)))
                review.append((left, top, left+size_x, top+size_y))
            scan(review, "review")
            selected = select_candidates(candidates, config.mask_iou_threshold)
        boundary_count = sum(c.partial for c in selected)
        # Overlapping large/small complete contours remain reviewable, never merged.
        conflicts = 0
        if selected:
            tree = STRtree([c.polygon for c in selected])
            for index, candidate in enumerate(selected):
                for other_index in tree.query(candidate.polygon):
                    if other_index <= index:
                        continue
                    other = selected[other_index]
                    if candidate.box[5] == other.box[5] and candidate.polygon.intersection(other.polygon).area >= 0.75 * min(candidate.polygon.area, other.polygon.area):
                        conflicts += 1
        warning = ""
        if boundary_count or conflicts:
            warning = f"识别结果需复核：{boundary_count} 个切块边界候选，{conflicts} 组轮廓重叠歧义"
        report({"stage": "merge", "completed": len(selected), "total": len(selected)})
        return np.asarray([c.box for c in selected], dtype=np.float32).reshape(-1, 6), warning


def _polygon_parts(geometry):
    if isinstance(geometry, Polygon):
        if geometry.area >= 0.5:
            yield geometry
    elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from _polygon_parts(part)


def polygons_from_mask(mask: np.ndarray, class_id: int, source: str, confidence=None) -> list[Annotation]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 2]
    annotations = []
    warning = "一个提示分出多个区域，请确认是否属于不同石头" if len(contours) > 1 else ""
    for contour in contours:
        # Sub-pixel simplification limits editing cost without destroying the outline.
        simplified = cv2.approxPolyDP(contour, 0.65, True).reshape(-1, 2)
        if len(simplified) < 3:
            continue
        polygon = Polygon(simplified)
        if not polygon.is_valid:
            polygon = Polygon(contour.reshape(-1, 2))
        contour_warning = warning
        if not polygon.is_valid:
            # OpenCV can trace a diagonal pixel join as a self-touching ring.
            polygon = make_valid(polygon)
            contour_warning = "SAM 轮廓在像素接点处已修正，请复核实例边界"
        for part in _polygon_parts(polygon):
            points = np.asarray(part.exterior.coords[:-1]).tolist()
            annotations.append(Annotation(points, class_id, source, confidence, contour_warning))
    return annotations


class Engine:
    """Lazy models, one serialized caller, cached SAM features per active image."""

    def __init__(self):
        self._lock = RLock()
        self._detector = self._sam = None
        self._detector_key = self._sam_key = self._image_key = None

    @staticmethod
    def _runtime(settings):
        settings.validate()
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("推理依赖尚未安装，请运行 install.ps1 -WithModels") from error
        if settings.device == "auto":
            return torch, "cuda:0" if torch.cuda.is_available() else "cpu"
        if settings.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请检查 GPU 版 PyTorch 或选择 CPU")
        return torch, "cuda:0" if settings.device == "cuda" else settings.device

    def _load_detector(self, settings, device, report):
        path = Path(settings.yolo_path)
        if not path.is_file():
            raise ValueError("请在模型设置中选择有效的 YOLO 分割权重文件")
        key = (str(path.resolve()), path.stat().st_mtime_ns, device, settings.backend_factory)
        if key == self._detector_key:
            return self._detector
        report({"stage": "load_yolo", "completed": 0, "total": 1})
        self._detector = None
        self._detector_key = None
        if settings.backend_factory:
            module_name, factory_name = settings.backend_factory.rsplit(":", 1)
            if module_name.endswith(".py"):
                spec = importlib.util.spec_from_file_location("makelabel_external_detector", module_name)
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
            else:
                module = importlib.import_module(module_name)
            detector = getattr(module, factory_name)(yolo_path=str(path), device=device)
            if not callable(getattr(detector, "fragment_predict", None)):
                raise ValueError("优化识别模块必须提供 fragment_predict 方法")
        else:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError("未安装 ultralytics，请运行 install.ps1 -WithModels") from error
            detector = TiledDetector(YOLO(str(path)), device)
        self._detector, self._detector_key = detector, key
        return detector

    def _load_sam(self, settings, device, report):
        path = Path(settings.sam_path)
        if not path.is_file():
            raise ValueError("请在模型设置中选择 SAM 权重；可用 tools/download_sam.py 下载官方 ViT-B 权重")
        key = (str(path.resolve()), path.stat().st_mtime_ns, settings.sam_type, device)
        if key != self._sam_key:
            report({"stage": "load_sam", "completed": 0, "total": 1})
            self._sam = None
            self._sam_key = self._image_key = None
            try:
                from segment_anything import SamPredictor, sam_model_registry
            except ImportError as error:
                raise RuntimeError("未安装 segment-anything，请运行 install.ps1 -WithModels") from error
            model = sam_model_registry[settings.sam_type](checkpoint=str(path))
            model.to(device=device)
            model.eval()
            self._sam = SamPredictor(model)
            self._sam_key = key
        return self._sam

    def _encode(self, predictor, image, image_key, report):
        if self._image_key != image_key:
            report({"stage": "encode", "completed": 0, "total": 1})
            # If encoding fails, the previous features must not be considered valid.
            self._image_key = None
            predictor.set_image(image, image_format="BGR")
            self._image_key = image_key
            report({"stage": "encode", "completed": 1, "total": 1})

    def automatic(self, image, image_key, settings, class_count, report, cancel: Event):
        with self._lock:
            torch, device = self._runtime(settings)
            # Validate SAM before expensive YOLO work, without allocating its model yet.
            if not Path(settings.sam_path).is_file():
                raise ValueError("请先配置 SAM 权重，自动标注需要 YOLO 和 SAM 两个模型")
            detector = self._load_detector(settings, device, report)
            if isinstance(detector, TiledDetector):
                boxes, warning = detector.predict(image, settings, report, cancel.is_set)
            else:
                results = detector.fragment_predict(image, config={
                    "confidence": settings.confidence, "inference_size": settings.inference_size,
                    "tile_size": settings.tile_size, "overlap_ratio": settings.overlap_ratio,
                    "max_detections_per_tile": settings.max_detections_per_tile,
                    "max_regions": settings.max_regions, "max_review_rounds": settings.max_review_rounds,
                    "mask_iou_threshold": settings.mask_iou_threshold,
                }, progress_callback=report)
                boxes = results[0].boxes.data.detach().cpu().numpy()
                review = getattr(results[0], "fragment_review", {})
                warning = "优化识别结果存在近似取舍，请人工复核" if review.get("approximate") else ""
            if cancel.is_set():
                raise InterruptedError("推理已取消")
            if len(boxes) == 0:
                return [], "未检测到石头；请确认图片确为空图，或用手绘/SAM 提示补注"
            if any(int(b[5]) != b[5] or not 0 <= int(b[5]) < class_count for b in boxes):
                raise ValueError("模型输出类别不在项目类别列表中，请核对模型和项目类别设置")
            predictor = self._load_sam(settings, device, report)
            height, width = image.shape[:2]
            annotations = []
            empty = 0
            # Bound full-resolution SAM output memory as in Issue #2; no N×H×W accumulation.
            batch = max(1, min(settings.sam_batch, (256 * 1024**2) // max(1, height * width * 4)))
            with torch.inference_mode():
                self._encode(predictor, image, image_key, report)
                for start in range(0, len(boxes), batch):
                    if cancel.is_set():
                        raise InterruptedError("推理已取消")
                    subset = boxes[start:start + batch]
                    expanded = subset[:, :4].copy()
                    dx = (expanded[:, 2] - expanded[:, 0]) * settings.box_expand_ratio
                    dy = (expanded[:, 3] - expanded[:, 1]) * settings.box_expand_ratio
                    expanded += np.stack([-dx, -dy, dx, dy], axis=1)
                    expanded[:, [0, 2]] = expanded[:, [0, 2]].clip(0, width)
                    expanded[:, [1, 3]] = expanded[:, [1, 3]].clip(0, height)
                    transformed = predictor.transform.apply_boxes_torch(torch.as_tensor(expanded, device=device), image.shape[:2])
                    masks, _, _ = predictor.predict_torch(None, None, boxes=transformed, multimask_output=False)
                    masks_cpu = masks[:, 0].detach().cpu().numpy()
                    del masks
                    for box, mask in zip(subset, masks_cpu):
                        pieces = polygons_from_mask(mask > 0, int(box[5]), "sam-auto", float(box[4]))
                        empty += not bool(pieces)
                        annotations.extend(pieces)
                    del masks_cpu
                    report({"stage": "sam", "completed": min(start + batch, len(boxes)), "total": len(boxes)})
            if empty:
                warning += f"；{empty} 个检测框未得到有效 SAM 轮廓，请人工补注"
            return annotations, warning.strip("；")

    def prompt(self, image, image_key, settings, class_id, points, labels, box, report, cancel: Event):
        with self._lock:
            torch, device = self._runtime(settings)
            predictor = self._load_sam(settings, device, report)
            if not points and box is None:
                raise ValueError("请先框选石头，或至少添加一个前景点")
            if box is None and 1 not in labels:
                raise ValueError("点选分割至少需要一个前景点")
            with torch.inference_mode():
                self._encode(predictor, image, image_key, report)
                if cancel.is_set():
                    raise InterruptedError("分割已取消")
                report({"stage": "sam", "completed": 0, "total": 1})
                masks, scores, _ = predictor.predict(
                    point_coords=np.asarray(points, dtype=np.float32) if points else None,
                    point_labels=np.asarray(labels, dtype=np.int32) if points else None,
                    box=np.asarray(box, dtype=np.float32) if box is not None else None,
                    multimask_output=True,
                )
                selected = int(np.argmax(scores))
                annotations = polygons_from_mask(masks[selected], class_id, "sam-prompt", float(scores[selected]))
                if not annotations:
                    raise ValueError("SAM 没有得到有效轮廓，请调整框或正负点")
                report({"stage": "sam", "completed": 1, "total": 1})
                return annotations
