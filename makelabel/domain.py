from __future__ import annotations

import copy
import math
import uuid
from dataclasses import asdict, dataclass, field

from shapely.geometry import Polygon


@dataclass
class Annotation:
    points: list[list[float]]
    class_id: int = 0
    source: str = "manual"
    confidence: float | None = None
    warning: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> Annotation:
        return cls(**value)

    def clone(self) -> Annotation:
        return copy.deepcopy(self)

    def validate(self, width: int, height: int, class_count: int) -> None:
        if type(self.class_id) is not int or not 0 <= self.class_id < class_count:
            raise ValueError(f"类别 {self.class_id} 不在项目类别列表中")
        if len(self.points) < 3:
            raise ValueError("轮廓至少需要 3 个顶点")
        for point in self.points:
            if len(point) != 2 or not all(math.isfinite(v) for v in point):
                raise ValueError("轮廓坐标包含无效数值")
            x, y = point
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError("轮廓坐标超出原图范围")
        polygon = Polygon(self.points)
        if not polygon.is_valid or polygon.area < 0.5:
            raise ValueError("轮廓自相交或面积过小，请修正顶点")

    def yolo_line(self, width: int, height: int, class_count: int) -> str:
        self.validate(width, height, class_count)
        coordinates = " ".join(f"{x / width:.8f} {y / height:.8f}" for x, y in self.points)
        return f"{self.class_id} {coordinates}"


def parse_yolo(text: str, width: int, height: int, class_count: int) -> list[Annotation]:
    annotations = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            if len(parts) < 7 or (len(parts) - 1) % 2:
                raise ValueError("需要 YOLO 分割多边形标签，不支持检测框格式")
            class_id = int(parts[0])
            values = [float(v) for v in parts[1:]]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError("归一化坐标必须在 0～1 之间")
            annotation = Annotation(
                [[values[i] * width, values[i + 1] * height] for i in range(0, len(values), 2)],
                class_id=class_id, source="imported",
            )
            annotation.validate(width, height, class_count)
            annotations.append(annotation)
        except (ValueError, TypeError) as error:
            raise ValueError(f"标签第 {number} 行：{error}") from error
    return annotations


class History:
    """Whole-document edits; review state belongs to the same undo transaction."""

    def __init__(self, annotations: list[Annotation], reviewed: bool = False):
        self.states = [(copy.deepcopy(annotations), reviewed)]
        self.index = 0

    def push(self, annotations: list[Annotation], reviewed: bool = False) -> None:
        snapshot = (copy.deepcopy(annotations), reviewed)
        if snapshot == self.states[self.index]:
            return
        self.states = self.states[:self.index + 1] + [snapshot]
        if len(self.states) > 100:
            self.states.pop(0)
        self.index = len(self.states) - 1

    def restore(self, direction: int) -> tuple[list[Annotation], bool]:
        self.index = max(0, min(len(self.states) - 1, self.index + direction))
        return copy.deepcopy(self.states[self.index])
