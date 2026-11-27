from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from .augmentation import augment_pixels, validate_augmentation
from .domain import Annotation, parse_yolo

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_ANY_REVISION = object()


class AnnotationConflict(ValueError):
    """The label was changed after the editor opened it."""


@contextmanager
def annotation_write_lock(path: Path):
    """Serialize annotation writes across the desktop and web processes."""
    lock = path.parent / ".locks" / (path.stem + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        # Closing the handle releases either kind of lock, including on exceptions.
        yield


def read_image(path: Path) -> np.ndarray:
    # Keep raw pixel coordinates consistent even for JPEGs carrying EXIF rotation.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".writing-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def relative_key(relative: str) -> str:
    return hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]


def _merge_duplicate_groups(groups, image_path, cancelled):
    parents = {key: key for key in groups}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    by_digest = {}
    for key, values in groups.items():
        for value in values:
            if cancelled():
                raise InterruptedError("导出已取消")
            with image_path(value["relative"]).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").digest()
            first_key = by_digest.setdefault(digest, key)
            parents[root(key)] = root(first_key)

    merged = defaultdict(list)
    for key, values in groups.items():
        merged[root(key)].extend(values)
    return merged


def _write_export_pair(staging, split, stem, image, label, relative):
    image_file = f"images/{split}/{stem}.png"
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"图片编码失败：{relative}")
    encoded.tofile(str(staging / image_file))
    (staging / "labels" / split / (stem + ".txt")).write_text(label, encoding="utf-8")
    return image_file


class Project:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        value = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
        if value.get("version") != 1:
            raise ValueError("不支持的项目版本")
        self.source = Path(value["source"])
        self.classes = value["classes"]
        self._check_classes(self.classes)
        self.images = value["images"]
        for relative in self.images:
            self.image_path(relative)

    @staticmethod
    def _check_classes(classes):
        if not classes or any(not isinstance(v, str) or not v.strip() for v in classes) or len(set(classes)) != len(classes):
            raise ValueError("类别名称不能为空或重复")

    @classmethod
    def create(cls, source: Path, directory: Path, classes: list[str]) -> Project:
        source = source.resolve()
        directory = directory.resolve()
        cls._check_classes(classes)
        if not source.is_dir():
            raise ValueError("图片文件夹不存在")
        # A workspace inside source would feed exports back into the image list.
        if directory == source or source in directory.parents:
            raise ValueError("项目保存位置请选择图片文件夹以外的目录")
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("项目目录非空，请打开已有项目或选择新的目录")
        images = sorted(p.relative_to(source).as_posix() for p in source.rglob("*")
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError("文件夹中没有支持的图片")
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "project.json", {
            "version": 1, "source": str(source), "classes": classes, "images": images,
            "created": datetime.now().isoformat(timespec="seconds"),
        })
        return cls(directory)

    def image_path(self, relative: str) -> Path:
        path = (self.source / relative).resolve()
        if path == self.source or self.source.resolve() not in path.parents:
            raise ValueError("项目包含越界的图片路径")
        return path

    def annotation_path(self, relative: str) -> Path:
        return self.directory / "annotations" / (relative_key(relative) + ".json")

    def load(self, relative: str) -> dict:
        path = self.annotation_path(relative)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return {"relative": relative, "annotations": [], "reviewed": False, "processed": False,
                    "warning": "", "revision": None}
        value = json.loads(raw)
        if value.get("relative") != relative:
            raise ValueError("标注文件与图片不匹配")
        stat = self.image_path(relative).stat()
        if value.get("file_size") != stat.st_size or value.get("mtime_ns") != stat.st_mtime_ns:
            raise ValueError(f"原图片已发生变化，旧标注不能自动套用：{relative}")
        value["annotations"] = [Annotation.from_dict(v) for v in value["annotations"]]
        value["revision"] = hashlib.sha256(raw).hexdigest()
        return value

    def save(self, relative: str, annotations: list[Annotation], width: int, height: int,
             *, reviewed: bool, processed: bool, warning: str = "", expected_stamp=None,
             expected_revision=_ANY_REVISION) -> str:
        for index, annotation in enumerate(annotations, 1):
            try:
                annotation.validate(width, height, len(self.classes))
            except ValueError as error:
                raise ValueError(f"对象 {index}：{error}") from error
        path = self.annotation_path(relative)
        with annotation_write_lock(path):
            stat = self.image_path(relative).stat()
            if expected_stamp is not None and tuple(expected_stamp) != (stat.st_mtime_ns, stat.st_size):
                raise ValueError("原图片在编辑或推理期间已被修改，本次结果未保存；请重新打开图片")
            if expected_revision is not _ANY_REVISION:
                try:
                    revision = hashlib.sha256(path.read_bytes()).hexdigest()
                except FileNotFoundError:
                    revision = None
                if revision != expected_revision:
                    raise AnnotationConflict("这张图的标注已在另一个窗口更新。请重新载入后再编辑。")
            atomic_json(path, {
                "relative": relative, "width": width, "height": height,
                "file_size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "annotations": [a.to_dict() for a in annotations],
                "reviewed": reviewed, "processed": processed, "warning": warning,
                "updated": datetime.now().isoformat(timespec="seconds"),
            })
            return hashlib.sha256(path.read_bytes()).hexdigest()

    def import_labels(self, relative: str, label_path: Path, width: int, height: int) -> list[Annotation]:
        return parse_yolo(label_path.read_text(encoding="utf-8-sig"), width, height, len(self.classes))

    def export_dataset(self, destination: Path, *, val_fraction: float = 0.2, reviewed_only: bool = True,
                       group_by_capture: bool = True, augmentation_count: int = 0, augmentation_mode: str = "mixed",
                       progress=None, cancelled=lambda: False) -> dict:
        validate_augmentation(augmentation_count, augmentation_mode)
        destination = destination.resolve()
        if destination.exists():
            raise ValueError("导出目录已存在，请选择一个新的目录，避免覆盖数据")
        if destination == self.source.resolve() or self.source.resolve() in destination.parents:
            raise ValueError("导出位置必须在原图片文件夹以外")
        if not 0 < val_fraction < 1:
            raise ValueError("验证集比例必须在 0～1 之间")
        documents = []
        for relative in self.images:
            value = self.load(relative)
            if value.get("reviewed") or (not reviewed_only and value.get("processed")):
                documents.append(value)
        if len(documents) < 2:
            raise ValueError("至少需要两张已保存的合格图片（可包含已审核的空图）才能划分训练集和验证集")
        groups = defaultdict(list)
        for value in documents:
            relative = value["relative"]
            match = re.search(r"(20\d{6})T\d{6}", Path(relative).name)
            group = (Path(relative).parent.as_posix() + "/" + match[1]) if match else Path(relative).parent.as_posix()
            groups[group if group_by_capture else relative].append(value)
        if augmentation_count:
            groups = _merge_duplicate_groups(groups, self.image_path, cancelled)
        if len(groups) < 2:
            if augmentation_count:
                raise ValueError("按当前采集分组及重复图归并后只有一组图片，无法划分训练集和验证集")
            raise ValueError("只有一个采集组，无法分组划分；请增加采集日期/子目录，或关闭分组划分")
        keys = sorted(groups)
        random.Random(42).shuffle(keys)
        val_keys, count = set(), 0
        for key in keys[:-1]:
            if count < max(1, round(len(documents) * val_fraction)):
                val_keys.add(key)
                count += len(groups[key])
        total = len(documents) + (len(documents) - count) * augmentation_count
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".makelabel-export-", dir=destination.parent))
        counts = {"train": 0, "val": 0, "objects": 0}
        if augmentation_count:
            counts["augmented"] = 0
        try:
            for split in ("train", "val"):
                (staging / "images" / split).mkdir(parents=True)
                (staging / "labels" / split).mkdir(parents=True)
            mapping = []
            for key, values in groups.items():
                split = "val" if key in val_keys else "train"
                for value in values:
                    if cancelled():
                        raise InterruptedError("导出已取消")
                    relative = value["relative"]
                    image = read_image(self.image_path(relative))
                    height, width = image.shape[:2]
                    if (width, height) != (value["width"], value["height"]):
                        raise ValueError(f"图片尺寸已改变：{relative}")
                    lines = [a.yolo_line(width, height, len(self.classes)) for a in value["annotations"]]
                    label = "".join(line + "\n" for line in lines)
                    # Unique IDs handle same stems / extensions / subdirectory names.
                    stem = relative_key(relative)
                    exported = _write_export_pair(staging, split, stem, image, label, relative)
                    record = {"source": relative, "exported": exported, "reviewed": value["reviewed"]}
                    mapping.append(record)
                    counts[split] += 1
                    counts["objects"] += len(lines)
                    if progress:
                        progress({"stage": "export", "completed": len(mapping), "total": total})
                    if split == "train":
                        for index in range(augmentation_count):
                            if cancelled():
                                raise InterruptedError("导出已取消")
                            copy, effect = augment_pixels(image, augmentation_mode, index, seed=int(stem, 16))
                            augmented = _write_export_pair(
                                staging, split, f"{stem}_aug{index + 1:02d}", copy, label, relative,
                            )
                            mapping.append({**record, "exported": augmented,
                                            "augmentation": {"effect": effect, "index": index + 1}})
                            counts["train"] += 1
                            counts["augmented"] += 1
                            counts["objects"] += len(lines)
                            if progress:
                                progress({"stage": "export", "completed": len(mapping), "total": total})
            if augmentation_count and cancelled():
                raise InterruptedError("导出已取消")
            (staging / "data.yaml").write_text(yaml.safe_dump({
                "path": str(destination), "train": "images/train", "val": "images/val",
                "names": dict(enumerate(self.classes)),
            }, allow_unicode=True, sort_keys=False), encoding="utf-8")
            atomic_json(staging / "manifest.json", {"version": 1, "counts": counts, "group_by_capture": group_by_capture, "files": mapping})
            staging.rename(destination)
        except BaseException:
            # Only remove the private temporary directory created in this method.
            if staging.parent == destination.parent and staging.name.startswith(".makelabel-export-"):
                shutil.rmtree(staging)
            raise
        return counts
