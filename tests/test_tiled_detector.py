from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from makelabel.inference import ModelSettings, TiledDetector


class Tensor:
    def __init__(self, data):
        self.data = data
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.data


class ContourModel:
    task = "segment"
    def predict(self, image, **kwargs):
        contours, _ = cv2.findContours((image[:, :, 0] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = [c.reshape(-1, 2).astype(float) for c in contours if len(c) >= 3]
        polygons = polygons[:kwargs["max_det"]]
        boxes = []
        for polygon in polygons:
            minimum, maximum = polygon.min(axis=0), polygon.max(axis=0)
            boxes.append([*minimum, *maximum, 0.9, 0])
        return [SimpleNamespace(boxes=SimpleNamespace(data=Tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 6))), masks=SimpleNamespace(xy=polygons))]


def test_tiled_detector_restores_global_coordinates_and_keeps_true_image_edge():
    image = np.zeros((1300, 2000, 3), dtype=np.uint8)
    image[0:80, 0:80] = 255
    image[400:550, 950:1100] = 255
    stages = []
    boxes, warning = TiledDetector(ContourModel(), "cpu").predict(
        image, ModelSettings(tile_size=512), lambda value: stages.append(value["stage"]), lambda: False)
    assert len(boxes) == 2
    coordinates = sorted(tuple(box[:4]) for box in boxes)
    assert coordinates == [(0, 0, 79, 79), (950, 400, 1099, 549)]
    assert not warning
    assert "tiles" in stages


def test_dense_detection_limit_is_not_reported_as_success():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[10:30, 10:30] = 255
    image[70:90, 70:90] = 255
    with pytest.raises(RuntimeError, match="检测上限"):
        TiledDetector(ContourModel(), "cpu").predict(
            image, ModelSettings(max_detections_per_tile=2), lambda value: None, lambda: False)


def test_cancelled_detector_does_not_infer_or_return_partial_success():
    with pytest.raises(InterruptedError):
        TiledDetector(ContourModel(), "cpu").predict(
            np.zeros((128, 128, 3), dtype=np.uint8), ModelSettings(), lambda value: None, lambda: True)
