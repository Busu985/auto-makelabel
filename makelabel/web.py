"""Serve local annotation projects to invited browsers on the LAN."""
from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from ipaddress import ip_address, ip_network
import json
import logging
import math
from pathlib import Path
import re
import secrets
import shutil
import socket
from threading import Event, Lock
from urllib.parse import parse_qs, quote, urlsplit

import cv2
import numpy as np

from .augmentation import validate_augmentation
from .domain import Annotation, parse_yolo
from .inference import Engine, ModelSettings
from .project import AnnotationConflict, Project, read_image
from .web_workspace import ModelOptions, ProjectLibrary, WebJobs, backup_project, export_archive, label_pending

LOG = logging.getLogger(__name__)
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/workbench.js": ("workbench.js", "text/javascript; charset=utf-8"),
}
IMAGE_ROUTE = re.compile(r"/images/(\d{1,8})(?:/(image|labels|sam|auto|import|simplify))?")
SCOPED_ROUTE = re.compile(r"/api/projects/(registered|[a-f0-9]{24})(/.*)?")
UPLOAD_ROUTE = re.compile(r"/api/imports/([a-f0-9]{24})/(file|annotation|finish|cancel)")
JOB_ROUTE = re.compile(r"/api/jobs/([A-Za-z0-9_-]{32})(/cancel)?")


class ApiError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def image_stamp(stat):
    # A string keeps the nanosecond timestamp exact in JavaScript.
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def coordinates(value, width, height):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("坐标需要包含 X、Y 两个数值")
    for number, maximum in zip(value, (width, height)):
        if type(number) not in (int, float) or not 0 <= number <= maximum:
            raise ValueError("坐标超出原图范围")
    return value


class WorkbenchServer(ThreadingHTTPServer):
    def __init__(self, address, project, token, settings, subnet=None, *, storage=None, yolo_options=(), sam_options=()):
        self.library = ProjectLibrary(storage, project)
        self.token = token.encode("ascii")
        self.models = ModelOptions(settings, yolo_options, sam_options)
        self.subnet = subnet
        self.engine = Engine()
        self.inference_lock = Lock()
        self.jobs = WebJobs()
        super().__init__(address, WorkbenchHandler)


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "AutoMakeLabel"
    timeout = 25

    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.reply(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                   "application/json; charset=utf-8")

    def download(self, job_id):
        job = self.server.jobs.get(job_id)
        if not job or not job.archive or job.view["state"] != "done":
            raise ApiError(404, "导出文件不存在或已经过期")
        filename = job.view["result"].get("filename", "makelabel-dataset.zip")
        with job.archive.open("rb") as source:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(filename, safe='')}")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(job.archive.stat().st_size))
            self.end_headers()
            shutil.copyfileobj(source, self.wfile, 1024 * 1024)

    def body(self):
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "需要 JSON 请求")
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 8 * 1024 * 1024:
            raise ApiError(413, "标注请求大小超出限制")
        value = json.loads(self.rfile.read(size))
        if not isinstance(value, dict):
            raise ValueError("请求格式错误")
        return value

    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request()

    def do_PUT(self):
        self.handle_request()

    def handle_request(self):
        try:
            self.dispatch()
        except AnnotationConflict as error:
            self.send_json(409, {"error": str(error)})
        except ApiError as error:
            self.send_json(error.status, {"error": str(error)})
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            self.send_json(400, {"error": str(error) or "请求数据无效"})
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            return
        except Exception:
            LOG.exception("Workbench request failed")
            self.send_json(500, {"error": "工作台处理失败，请查看主机日志。"})

    def dispatch(self):
        if self.server.subnet is not None and ip_address(self.client_address[0]) not in self.server.subnet:
            raise ApiError(403, "该工作台仅限指定局域网访问")
        path = urlsplit(self.path).path
        if self.command == "GET" and path in ASSETS:
            filename, content_type = ASSETS[path]
            self.reply(200, files("makelabel").joinpath("web_static", filename).read_bytes(), content_type)
            return
        if self.command == "GET" and re.fullmatch(r"/download/[A-Za-z0-9_-]{32}", path):
            self.download(path.rsplit("/", 1)[1])
            return
        if self.command != "GET":
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                raise ApiError(403, "请从工作台页面提交修改")
        auth = self.headers.get("Authorization", "").encode("utf-8")
        if not hmac.compare_digest(auth, b"Bearer " + self.server.token):
            raise ApiError(401, "需要正确的访问码")
        server = self.server
        if self.command == "GET" and path == "/api/projects":
            self.send_json(200, {"projects": server.library.catalog(), "imports": server.library.storage is not None})
            return
        if path == "/api/models":
            if self.command == "POST":
                server.models.settings(self.body())
            elif self.command != "GET":
                raise ApiError(405, "不支持的模型配置操作")
            self.send_json(200, server.models.listing())
            return
        if self.command == "POST" and path == "/api/imports":
            self.send_json(201, {"id": server.library.begin(self.body())})
            return
        upload = UPLOAD_ROUTE.fullmatch(path)
        if upload:
            self.handle_upload(upload)
            return
        task = JOB_ROUTE.fullmatch(path)
        if task:
            job = server.jobs.get(task[1])
            if not job:
                raise ApiError(404, "任务已经过期或不存在")
            if self.command == "POST" and task[2]:
                if job.view["state"] == "running":
                    job.cancel.set()
            elif self.command != "GET" or task[2]:
                raise ApiError(405, "不支持的任务操作")
            self.send_json(200, job.view)
            return
        scoped = SCOPED_ROUTE.fullmatch(path)
        if not scoped:
            raise ApiError(404, "找不到该项目功能")
        project = server.library.open(scoped[1])
        if project is None:
            raise ApiError(404, "找不到该标注项目")
        path = scoped[2] or ""
        if self.command == "GET" and path == "":
            rows = []
            for index, relative in enumerate(project.images):
                try:
                    value = project.load(relative)
                    state = "reviewed" if value["reviewed"] else "pending" if value["processed"] else "new"
                except (OSError, ValueError):
                    state = "unavailable"
                rows.append({"index": index, "name": relative, "state": state})
            self.send_json(200, {"classes": project.classes, "images": rows})
            return
        if self.command == "POST" and path in ("/batch", "/export", "/local-backup"):
            self.start_job(project, path, self.body())
            return
        route = IMAGE_ROUTE.fullmatch(path)
        if not route or int(route[1]) >= len(project.images):
            raise ApiError(404, "找不到该图片或功能")
        relative = project.images[int(route[1])]
        action = route[2]
        image_path = project.image_path(relative)
        stat = image_path.stat()
        stamp = image_stamp(stat)
        doc = project.load(relative)
        if self.command == "GET" and action is None:
            if "width" not in doc:
                doc["height"], doc["width"] = read_image(image_path).shape[:2]
            doc["annotations"] = [ann.to_dict() for ann in doc["annotations"]]
            doc["image_stamp"] = stamp
            self.send_json(200, doc)
            return
        if self.command == "GET" and action == "image":
            image = read_image(image_path)
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise ApiError(422, "无法编码原图")
            self.reply(200, encoded.tobytes(), "image/png")
            return
        if (self.command, action) not in {
            ("PUT", "labels"), ("POST", "sam"), ("POST", "auto"), ("POST", "import"), ("POST", "simplify"),
        }:
            raise ApiError(405, "该图片操作不支持此请求")
        payload = self.body()
        if "revision" not in payload or payload["revision"] != doc["revision"]:
            raise AnnotationConflict("这张图的标注已更新。请重新载入后再编辑。")
        if payload.get("image_stamp") != stamp:
            raise AnnotationConflict("原图已更换。请重新载入后再编辑。")
        image = read_image(image_path)
        height, width = image.shape[:2]
        if action == "labels":
            self.save_labels(project, relative, doc, payload, width, height, stat)
        elif action == "import":
            content = payload.get("text")
            if not isinstance(content, str):
                raise ValueError("请选择 YOLO 多边形标签文本")
            labels = parse_yolo(content, width, height, len(project.classes))
            self.send_json(200, {"annotations": [label.to_dict() for label in labels]})
        elif action == "simplify":
            label = Annotation.from_dict(payload["annotation"])
            label.validate(width, height, len(project.classes))
            points = np.asarray(label.points, dtype=np.float32).reshape(-1, 1, 2)
            label.points = cv2.approxPolyDP(points, 1.0, True).reshape(-1, 2).tolist()
            label.validate(width, height, len(project.classes))
            self.send_json(200, {"points": label.points})
        else:
            self.infer(project, action, payload, image, (str(image_path), stat.st_mtime_ns, stat.st_size))

    def handle_upload(self, route):
        library = self.server.library
        if self.command == "PUT" and route[2] == "file":
            name = parse_qs(urlsplit(self.path).query).get("path", [""])[0]
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 256 * 1024 * 1024:
                raise ApiError(413, "单张图片最多 256 MB")
            library.upload(route[1], name, self.rfile, size)
            result = {"uploaded": True}
        elif self.command == "POST" and route[2] == "finish":
            result = library.finish(route[1])
        elif self.command == "POST" and route[2] == "annotation":
            library.import_annotation(route[1], self.body())
            result = {"uploaded": True}
        elif self.command == "POST" and route[2] == "cancel":
            library.cancel(route[1])
            result = {"cancelled": True}
        else:
            raise ApiError(405, "不支持的上传操作")
        self.send_json(200, result)

    def start_job(self, project, path, payload):
        server = self.server
        if path == "/batch":
            settings = server.models.settings(payload.get("models"))

            def run(job, progress):
                if not server.inference_lock.acquire(blocking=False):
                    raise ValueError("另一位使用者正在运行分割，请稍后重试。")
                try:
                    return label_pending(project, server.engine, settings, job, progress)
                finally:
                    server.inference_lock.release()
        elif path == "/local-backup":
            include_images = payload.get("include_images")
            if type(include_images) is not bool:
                raise ValueError("是否打包原图的选项无效")

            def run(job, progress):
                return backup_project(project, include_images, job, progress, server.library.storage)
        else:
            ratio, reviewed, grouped = payload.get("ratio"), payload.get("reviewed_only"), payload.get("grouped")
            if type(ratio) is not int or not 1 <= ratio <= 90 or type(reviewed) is not bool or type(grouped) is not bool:
                raise ValueError("导出比例或审核选项无效")
            augmentation_count = payload.get("augmentation_count", 0)
            augmentation_mode = payload.get("augmentation_mode", "mixed")
            validate_augmentation(augmentation_count, augmentation_mode)

            def run(job, progress):
                return export_archive(
                    project, ratio / 100, reviewed, grouped, job, progress, server.library.storage,
                    augmentation_count=augmentation_count, augmentation_mode=augmentation_mode,
                )

        self.send_json(202, {"id": server.jobs.start(run)})

    def save_labels(self, project, relative, doc, payload, width, height, stat):
        records = payload.get("annotations")
        reviewed = payload.get("reviewed")
        if not isinstance(records, list) or len(records) > 5000 or type(reviewed) is not bool:
            raise ValueError("标注数量或审核状态无效")
        annotations = []
        for record in records:
            annotation = Annotation.from_dict(record)
            if not isinstance(annotation.id, str) or not 0 < len(annotation.id) <= 80:
                raise ValueError("标注编号无效")
            if not isinstance(annotation.points, list) or len(annotation.points) > 10000:
                raise ValueError("轮廓顶点数量无效")
            for point in annotation.points:
                coordinates(point, width, height)
            if annotation.confidence is not None and (
                type(annotation.confidence) not in (int, float) or not math.isfinite(annotation.confidence)
            ):
                raise ValueError("置信度无效")
            if not isinstance(annotation.source, str) or not isinstance(annotation.warning, str):
                raise ValueError("标注来源或提示无效")
            annotations.append(annotation)
        if len({ann.id for ann in annotations}) != len(annotations):
            raise ValueError("存在重复的标注编号")
        warning = payload.get("warning", doc["warning"])
        if not isinstance(warning, str) or len(warning) > 1500:
            raise ValueError("图片提示无效")
        revision = project.save(
            relative, annotations, width, height, reviewed=reviewed, processed=True, warning=warning,
            expected_stamp=(stat.st_mtime_ns, stat.st_size), expected_revision=payload["revision"],
        )
        self.send_json(200, {"revision": revision, "state": "reviewed" if reviewed else "pending"})

    def infer(self, project, action, payload, image, key):
        server = self.server
        height, width = image.shape[:2]
        settings = server.models.settings(payload.get("models"))
        if action == "sam":
            points = payload.get("points", [])
            labels = payload.get("labels", [])
            box = payload.get("box")
            class_id = payload.get("class_id", 0)
            if (not isinstance(points, list) or len(points) > 32 or not isinstance(labels, list)
                    or len(labels) != len(points) or any(type(v) is not int or v not in (0, 1) for v in labels)
                    or type(class_id) is not int or not 0 <= class_id < len(project.classes)):
                raise ValueError("SAM 提示或类别无效")
            for point in points:
                coordinates(point, width, height)
            if box is not None:
                if not isinstance(box, list) or len(box) != 4:
                    raise ValueError("SAM 提示框无效")
                coordinates(box[:2], width, height)
                coordinates(box[2:], width, height)
                if box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError("SAM 提示框范围无效")
        if not server.inference_lock.acquire(blocking=False):
            raise ApiError(429, "另一位用户正在运行分割，请稍后重试。")
        try:
            if action == "sam":
                annotations = server.engine.prompt(image, key, settings, class_id, points, labels, box,
                                                   lambda _: None, Event())
                warning = ""
            else:
                annotations, warning = server.engine.automatic(image, key, settings,
                                                                len(project.classes), lambda _: None, Event())
        finally:
            server.inference_lock.release()
        self.send_json(200, {"annotations": [ann.to_dict() for ann in annotations], "warning": warning})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Existing AutoMakeLabel project to register")
    parser.add_argument("--projects-dir", type=Path, help="Host directory for imported web projects")
    parser.add_argument("--host", default="127.0.0.1", help="Local IPv4 address to listen on")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--subnet", type=ip_network, help="Only accept connections from this LAN subnet")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--yolo", default="")
    parser.add_argument("--sam", default="")
    parser.add_argument("--yolo-option", action="append", default=[])
    parser.add_argument("--sam-option", action="append", default=[])
    parser.add_argument("--backend-factory", default="", help="Optional trusted detector adapter on this host")
    args = parser.parse_args()
    if args.project is None and args.projects_dir is None:
        parser.error("请指定已有项目或网页项目保存目录")
    if not args.token_file.exists():
        args.token_file.parent.mkdir(parents=True, exist_ok=True)
        with args.token_file.open("x", encoding="ascii") as stream:
            stream.write(secrets.token_urlsafe(24) + "\n")
    token = args.token_file.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{24,128}", token):
        parser.error("访问码文件内容无效")
    logging.basicConfig(level=logging.INFO)
    settings = ModelSettings(yolo_path=args.yolo, sam_path=args.sam, backend_factory=args.backend_factory)
    registered = Project(args.project) if args.project else None
    with WorkbenchServer((args.host, args.port), registered, token, settings, args.subnet,
                         storage=args.projects_dir, yolo_options=args.yolo_option, sam_options=args.sam_option) as server:
        print(f"AutoMakeLabel listening on http://{args.host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
