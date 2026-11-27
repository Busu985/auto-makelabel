"""Portable backups with YOLO labels and editable project annotations."""

from collections import Counter
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .domain import Annotation
from .project import Project, read_image, relative_key


def backup_name(project):
    config = json.loads((project.directory / "project.json").read_text(encoding="utf-8"))
    name = config.get("name") or project.directory.name
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:72] or "AutoMakeLabel"
    return stem + "-标注.zip"


def write_project_backup(project, destination, *, include_images=False, progress=None, cancelled=lambda: False):
    destination = destination.resolve()
    if destination.exists():
        raise ValueError("备份文件已存在，请选择新的 ZIP 文件名")
    config = json.loads((project.directory / "project.json").read_text(encoding="utf-8"))
    paths = {name: Path(name).with_suffix(".txt") for name in project.images}
    used = Counter(path.as_posix().casefold() for path in paths.values())
    entries = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".makelabel-backup-", dir=destination.parent) as staging:
        archive = Path(staging) / "project.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
            for index, relative in enumerate(project.images, 1):
                if cancelled():
                    raise InterruptedError
                document = project.load(relative)
                image_entry = f"images/{relative}" if include_images else None
                if image_entry:
                    output.write(project.image_path(relative), image_entry, compress_type=ZIP_STORED)
                if document["processed"]:
                    labels = document.pop("annotations")
                    document.pop("revision", None)
                    native_entry = "annotations/" + relative_key(relative) + ".json"
                    native = {**document, "annotations": [ann.to_dict() for ann in labels]}
                    output.writestr(native_entry, json.dumps(native, ensure_ascii=False, allow_nan=False))
                    label_path = paths[relative]
                    if used[label_path.as_posix().casefold()] > 1:
                        label_path = label_path.with_name(f"{label_path.stem}-{relative_key(relative)}.txt")
                        while label_path.as_posix().casefold() in used:
                            label_path = label_path.with_name("_" + label_path.name)
                        used[label_path.as_posix().casefold()] = 1
                    yolo_entry = "labels/" + label_path.as_posix()
                    lines = (ann.yolo_line(document["width"], document["height"], len(project.classes))
                             for ann in labels)
                    output.writestr(yolo_entry, "".join(line + "\n" for line in lines))
                    entries.append({"image": relative, "archive_image": image_entry,
                                    "annotation": native_entry, "yolo_label": yolo_entry,
                                    "reviewed": document["reviewed"]})
                if progress:
                    progress({"stage": "backup", "completed": index, "total": len(project.images)})
            if not entries:
                raise ValueError("项目还没有已保存的标注。请先标注并保存，再保存到本机。")
            config["source"] = "images"
            output.writestr("project.json", json.dumps(config, ensure_ascii=False, allow_nan=False, indent=2))
            output.writestr("manifest.json", json.dumps({"files": entries}, ensure_ascii=False, indent=2))
            output.writestr("标签说明.txt", (
                "labels 中是 YOLO 多边形标签，annotations 中是可继续编辑的项目标注。\n"
                "manifest.json 记录每份标签对应的原图和审核状态。\n"
                "恢复标注时，先解压，再打开「导入图片文件夹」。原图目录选包内 images"
                "（如已包含）或原来使用的图片目录；已有标注项目选解压后的项目。\n"
            ))
        if cancelled():
            raise InterruptedError
        if destination.exists():
            raise ValueError("备份文件已存在，请选择新的 ZIP 文件名")
        archive.rename(destination)
    return len(entries)


def import_project_annotations(source, destination, config_path, *, progress=None, cancelled=lambda: False):
    source, destination = source.resolve(), destination.resolve()
    if destination == source or source in destination.parents:
        raise ValueError("项目保存位置请选择图片文件夹以外的目录")
    if destination.exists():
        raise ValueError("请选择一个新的项目目录")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("version") != 1:
        raise ValueError("不支持的项目版本")
    native = config_path.parent / "annotations"
    labels = {path.name: path for path in native.glob("*.json")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".makelabel-import-", dir=destination.parent) as staging:
        stage = Path(staging) / "project"
        project = Project.create(source, stage, config["classes"])
        for index, relative in enumerate(project.images, 1):
            if cancelled():
                raise InterruptedError
            if progress:
                progress({"stage": "import", "completed": index - 1, "total": len(project.images)})
            label = labels.pop(project.annotation_path(relative).name, None)
            if label is None:
                continue
            data = json.loads(label.read_text(encoding="utf-8"))
            image = project.image_path(relative)
            stat = image.stat()
            height, width = read_image(image).shape[:2]
            if (data["relative"], data["width"], data["height"], data["file_size"]) != (
                relative, width, height, stat.st_size
            ):
                raise ValueError(f"原项目的标注与所选图片不匹配：{relative}")
            if type(data["reviewed"]) is not bool or type(data["processed"]) is not bool:
                raise ValueError(f"原项目审核状态无效：{relative}")
            project.save(relative, [Annotation.from_dict(raw) for raw in data["annotations"]], width, height,
                         reviewed=data["reviewed"], processed=data["processed"], warning=data.get("warning", ""),
                         expected_stamp=(stat.st_mtime_ns, stat.st_size))
        if labels:
            raise ValueError("原项目中有标注找不到对应图片，请选择完整的原图目录")
        if cancelled():
            raise InterruptedError
        if progress:
            progress({"stage": "import", "completed": len(project.images), "total": len(project.images)})
        if destination.exists():
            raise ValueError("请选择一个新的项目目录")
        stage.rename(destination)
    return Project(destination)
