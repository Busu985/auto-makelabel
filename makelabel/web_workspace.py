"""Storage and background operations for the LAN annotation workbench."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import logging
from pathlib import Path, PureWindowsPath
import re
import secrets
import shutil
import tempfile
from threading import Event, Lock, Thread
from time import monotonic
from zipfile import ZIP_STORED, ZipFile

import yaml

from .domain import Annotation
from .inference import ModelSettings
from .project import IMAGE_EXTENSIONS, AnnotationConflict, Project, atomic_json, read_image, relative_key
from .project_backup import backup_name, write_project_backup

LOG = logging.getLogger(__name__)
PROJECT_ID = re.compile(r"[a-f0-9]{24}")
MODEL_LIMITS = {
    "confidence": (.01, 1, .05), "tile_size": (128, 8192, 128),
    "inference_size": (128, 4096, 32), "overlap_ratio": (0, .75, .05),
    "mask_iou_threshold": (.1, 1, .05), "max_detections_per_tile": (20, 5000, 50),
    "max_regions": (1, 4096, 16), "max_review_rounds": (0, 8, 1),
    "sam_batch": (1, 32, 1), "box_expand_ratio": (0, .5, .01),
}


def safe_image_parts(relative):
    if not isinstance(relative, str) or len(relative) > 1500:
        raise ValueError("图片相对路径无效")
    parts = relative.split("/")
    if any(not part or part in (".", "..") or part.endswith((".", " "))
           or PureWindowsPath(part).is_reserved() or re.search(r'[<>:"\\|?*\x00-\x1f]', part) for part in parts):
        raise ValueError("图片文件名或子目录不受支持")
    if Path(parts[-1]).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("图片格式不受支持")
    return parts


class ProjectLibrary:
    def __init__(self, storage: Path | None, registered: Project | None):
        self.storage = storage.resolve() if storage is not None else None
        self.registered = registered
        self.transfer_lock = Lock()
        if self.storage is not None:
            self.storage.mkdir(parents=True, exist_ok=True)

    def catalog(self):
        entries = []
        if self.registered:
            entries.append({"id": "registered", "name": self.registered.directory.name,
                            "count": len(self.registered.images)})
        if self.storage:
            for folder in sorted(self.storage.iterdir()):
                path = folder / "workbench/project.json"
                if PROJECT_ID.fullmatch(folder.name) and path.is_file():
                    config = json.loads(path.read_text(encoding="utf-8"))
                    entries.append({"id": folder.name, "name": config["name"], "count": len(config["images"])})
        return entries

    def open(self, project_id):
        if project_id == "registered" and self.registered:
            return Project(self.registered.directory)
        if self.storage and PROJECT_ID.fullmatch(project_id):
            directory = self.storage / project_id / "workbench"
            if (directory / "project.json").is_file():
                return Project(directory)
        return None

    def stage_path(self, import_id):
        if self.storage is None or not PROJECT_ID.fullmatch(import_id):
            raise ValueError("找不到上传会话")
        return self.storage / (".incoming-" + import_id)

    def begin(self, payload):
        if self.storage is None:
            raise ValueError("主机尚未配置网页项目目录")
        name, classes, count = payload.get("name"), payload.get("classes"), payload.get("count")
        if not isinstance(name, str) or not name.strip() or len(name) > 120:
            raise ValueError("请输入项目名称")
        if type(count) is not int or count < 1:
            raise ValueError("请选择包含图片的文件夹")
        if not isinstance(classes, list) or not all(isinstance(v, str) and len(v) <= 100 for v in classes):
            raise ValueError("类别列表无效")
        Project._check_classes(classes)
        import_id = secrets.token_hex(12)
        folder = self.stage_path(import_id)
        (folder / "images").mkdir(parents=True)
        atomic_json(folder / "upload.json", {"name": name.strip(), "classes": classes, "count": count})
        return import_id

    def upload(self, import_id, name, stream, size):
        parts = safe_image_parts(name)
        stage = self.stage_path(import_id)
        with self.transfer_lock:
            if not (stage / "upload.json").is_file():
                raise ValueError("找不到上传会话，请重新选择文件夹")
            target = stage.joinpath("images", *parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError(f"存在同名图片：{name}")
            partial = target.with_name(target.name + ".upload")
            try:
                with partial.open("wb") as output:
                    remaining = size
                    while remaining:
                        chunk = stream.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise ValueError(f"图片上传中断：{name}")
                        output.write(chunk)
                        remaining -= len(chunk)
                partial.rename(target)
            finally:
                partial.unlink(missing_ok=True)

    def finish(self, import_id):
        stage = self.stage_path(import_id)
        with self.transfer_lock:
            properties = json.loads((stage / "upload.json").read_text(encoding="utf-8"))
            images = stage / "images"
            paths = sorted(p.relative_to(images).as_posix() for p in images.rglob("*")
                           if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if len(paths) != properties["count"]:
                raise ValueError("上传的图片数量与所选文件夹不一致")
            target = stage.parent / import_id
            native = stage / "native"
            labels = {path.name: path for path in native.glob("*.json")}
            for name in paths:
                image_path = images / name
                height, width = read_image(image_path).shape[:2]
                annotation_name = relative_key(name) + ".json"
                label_path = labels.pop(annotation_name, None)
                if label_path is None:
                    continue
                data = json.loads(label_path.read_text(encoding="utf-8"))
                stat = image_path.stat()
                if (data["relative"] != name or (data["width"], data["height"]) != (width, height)
                        or data["file_size"] != stat.st_size):
                    raise ValueError(f"原项目的标注与所选图片不匹配：{name}")
                if type(data["reviewed"]) is not bool or type(data["processed"]) is not bool:
                    raise ValueError(f"原项目审核状态无效：{name}")
                for raw in data["annotations"]:
                    Annotation.from_dict(raw).validate(width, height, len(properties["classes"]))
                data["mtime_ns"] = stat.st_mtime_ns
                atomic_json(stage / "workbench/annotations" / annotation_name, data)
            if labels:
                raise ValueError("原项目中有标注找不到对应图片，请选择完整的原图目录")
            atomic_json(stage / "workbench/project.json", {
                "version": 1, "source": str(target / "images"), "classes": properties["classes"],
                "images": paths, "name": properties["name"],
            })
            stage.rename(target)
        return {"id": import_id}

    def import_annotation(self, import_id, data):
        name = data.get("relative")
        safe_image_parts(name)
        stage = self.stage_path(import_id)
        with self.transfer_lock:
            if not (stage / "upload.json").is_file():
                raise ValueError("找不到上传会话")
            atomic_json(stage / "native" / (relative_key(name) + ".json"), data)

    def cancel(self, import_id):
        stage = self.stage_path(import_id)
        with self.transfer_lock:
            if (stage / "upload.json").is_file():
                shutil.rmtree(stage)


class ModelOptions:
    def __init__(self, defaults, yolo_options=(), sam_options=()):
        self.defaults = defaults
        self.yolo = {"default": defaults.yolo_path}
        self.sam = {"default": defaults.sam_path}
        for i, path in enumerate(yolo_options):
            self.yolo[str(i)] = path
        for i, path in enumerate(sam_options):
            self.sam[str(i)] = path

    def listing(self):
        def names(options):
            return [{"id": key, "name": Path(value).name, "available": Path(value).is_file()}
                    for key, value in options.items() if value]
        defaults = asdict(self.defaults)
        return {"yolo": names(self.yolo), "sam": names(self.sam), "adapter": bool(self.defaults.backend_factory),
                "defaults": {k: defaults[k] for k in (*MODEL_LIMITS, "device", "sam_type")},
                "limits": MODEL_LIMITS}

    def settings(self, values):
        if values is None:
            return self.defaults
        if not isinstance(values, dict):
            raise ValueError("模型设置无效")
        updates = {}
        for key, (lower, upper, _) in MODEL_LIMITS.items():
            if key in values:
                value = values[key]
                expected = type(getattr(self.defaults, key))
                if type(value) not in (int, float) or expected is int and type(value) is not int or not lower <= value <= upper:
                    raise ValueError(f"模型参数超出范围：{key}")
                updates[key] = expected(value)
        for key, choices in {"device": ("auto", "cpu", "cuda"), "sam_type": ("vit_b", "vit_l", "vit_h")}.items():
            if key in values:
                if values[key] not in choices:
                    raise ValueError(f"模型选项无效：{key}")
                updates[key] = values[key]
        for key, choices in (("yolo", self.yolo), ("sam", self.sam)):
            if key in values:
                if not isinstance(values[key], str) or values[key] not in choices:
                    raise ValueError("请选择主机已登记的模型权重")
                updates[key + "_path"] = choices[values[key]]
        settings = replace(self.defaults, **updates)
        settings.validate()
        return settings


@dataclass
class WebJob:
    id: str
    cancel: Event = field(default_factory=Event)
    view: dict = field(default_factory=lambda: {"state": "running", "progress": {}})
    archive: Path | None = None
    expires: float | None = None


class WebJobs:
    def __init__(self):
        self.lock = Lock()
        self.jobs: dict[str, WebJob] = {}

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job and (job.expires is None or job.expires > monotonic()):
                return job
        return None

    def start(self, action):
        self.clean_expired()
        with self.lock:
            if sum(job.expires is None for job in self.jobs.values()) >= 4:
                raise ValueError("主机已有多个任务正在运行，请等已有任务完成")
            job = WebJob(secrets.token_urlsafe(24))
            self.jobs[job.id] = job

        def progress(value):
            job.view = {**job.view, "progress": value}

        def run():
            try:
                result = action(job, progress)
                job.view = {**job.view, "state": "cancelled" if job.cancel.is_set() else "done", "result": result}
            except InterruptedError:
                job.view = {**job.view, "state": "cancelled"}
            except ValueError as error:
                job.view = {**job.view, "state": "error", "error": str(error)}
            except Exception:
                LOG.exception("Web job failed")
                job.view = {**job.view, "state": "error", "error": "主机任务失败，请查看主机日志。"}
            finally:
                job.expires = monotonic() + 20 * 60

        Thread(target=run, daemon=True).start()
        return job.id

    def clean_expired(self):
        with self.lock:
            expired = [job_id for job_id, job in self.jobs.items()
                       if job.expires is not None and job.expires <= monotonic()]
            for job_id in expired:
                job = self.jobs.pop(job_id)
                if job.archive:
                    shutil.rmtree(job.archive.parent, ignore_errors=True)


def label_pending(project, engine, settings, job, progress):
    todo = [rel for rel in project.images if not project.load(rel)["processed"]]
    processed = skipped = 0
    for index, relative in enumerate(todo, 1):
        if job.cancel.is_set():
            break
        doc = project.load(relative)
        if doc["processed"]:
            skipped += 1
            continue
        path = project.image_path(relative)
        stamp = path.stat()
        key = (str(path), stamp.st_mtime_ns, stamp.st_size)
        image = read_image(path)

        def report(value):
            progress({**value, "image": relative, "image_index": index, "image_total": len(todo)})

        try:
            annotations, warning = engine.automatic(image, key, settings, len(project.classes), report, job.cancel)
        except InterruptedError:
            break
        if job.cancel.is_set():
            break
        try:
            height, width = image.shape[:2]
            project.save(relative, annotations, width, height, reviewed=False, processed=True, warning=warning,
                         expected_stamp=key[1:], expected_revision=doc["revision"])
            processed += 1
        except AnnotationConflict:
            skipped += 1
    return {"processed": processed, "skipped": skipped}


def export_archive(project, fraction, reviewed_only, grouped, job, progress, storage=None, *,
                   augmentation_count=0, augmentation_mode="mixed"):
    directory = Path(tempfile.mkdtemp(prefix=".makelabel-web-export-", dir=storage))
    dataset = directory / "dataset"
    try:
        counts = project.export_dataset(dataset, val_fraction=fraction, reviewed_only=reviewed_only,
                                        group_by_capture=grouped, augmentation_count=augmentation_count,
                                        augmentation_mode=augmentation_mode, progress=progress,
                                        cancelled=job.cancel.is_set)
        config = dataset / "data.yaml"
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        data.pop("path")
        config.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        archive = directory / "dataset.zip"
        with ZipFile(archive, "w", compression=ZIP_STORED) as output:
            paths = [file for file in dataset.rglob("*") if file.is_file()]
            for i, file in enumerate(paths, 1):
                if job.cancel.is_set():
                    raise InterruptedError
                output.write(file, file.relative_to(dataset).as_posix())
                progress({"stage": "zip", "completed": i, "total": len(paths)})
        shutil.rmtree(dataset)
        job.archive = archive
        return {**counts, "download": "/download/" + job.id}
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def backup_project(project, include_images, job, progress, storage=None):
    """Package editable labels independently of training splits and audit state."""
    filename = backup_name(project)
    directory = Path(tempfile.mkdtemp(prefix=".makelabel-web-backup-", dir=storage))
    archive = directory / "project.zip"
    try:
        count = write_project_backup(project, archive, include_images=include_images,
                                     progress=progress, cancelled=job.cancel.is_set)
        job.archive = archive
        return {"download": "/download/" + job.id, "filename": filename, "images": count}
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
