from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Thread
from zipfile import ZipFile

import pytest

from makelabel.domain import Annotation
from makelabel.inference import ModelSettings
from makelabel.project import Project
from makelabel.web import WorkbenchServer
from makelabel.web_workspace import ProjectLibrary, WebJob, backup_project, export_archive

from test_project import write_image


def test_web_and_desktop_share_revision_and_reject_stale_updates(tmp_path):
    source = tmp_path / "images"
    write_image(source / "stone.jpg")
    project = Project.create(source, tmp_path / "project", ["stone"])
    server = WorkbenchServer(("127.0.0.1", 0), project, "test-code", ModelSettings())
    worker = Thread(target=server.serve_forever)
    worker.start()

    def request(method, suffix, payload=None, token="test-code"):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
            connection.request(method, "/api/projects/registered/images/0" + suffix,
                               json.dumps(payload) if payload else None, headers)
            reply = connection.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            connection.close()

    try:
        assert request("GET", "", token="wrong")[0] == 401
        status, document = request("GET", "")
        assert status == 200
        assert document["revision"] is None
        annotation = Annotation([[10, 10], [60, 10], [40, 45]])
        payload = {"revision": document["revision"], "image_stamp": document["image_stamp"],
                   "reviewed": True, "annotations": [annotation.to_dict()]}
        with ThreadPoolExecutor(max_workers=2) as clients:
            responses = list(clients.map(lambda _: request("PUT", "/labels", payload), range(2)))
        assert sorted(status for status, _ in responses) == [200, 409]
        desktop = Project(project.directory)
        reopened = desktop.load("stone.jpg")
        assert reopened["annotations"] == [annotation]
        revision = desktop.save("stone.jpg", [annotation], 120, 80, reviewed=False, processed=True,
                                expected_revision=reopened["revision"])
        assert request("PUT", "/labels", {**payload, "revision": reopened["revision"]})[0] == 409
        assert request("GET", "")[1]["revision"] == revision
        assert not desktop.load("stone.jpg")["reviewed"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_import_directory_creates_independent_project_and_preserves_existing_labels(tmp_path):
    library = ProjectLibrary(tmp_path / "web", None)
    sample = tmp_path / "sample.jpg"
    write_image(sample)
    payload = sample.read_bytes()
    args = {"name": "何总工的新数据集", "classes": ["stone"], "count": 2}
    key = library.begin(args)
    with pytest.raises(ValueError, match="文件名"):
        library.upload(key, "../outside.jpg", BytesIO(payload), len(payload))
    library.upload(key, "20261123/a.jpg", BytesIO(payload), len(payload))
    with pytest.raises(ValueError, match="数量"):
        library.finish(key)
    assert library.catalog() == []
    library.upload(key, "20261124/a.jpg", BytesIO(payload), len(payload))
    relative = "20261123/a.jpg"
    label = Annotation([[2, 2], [20, 2], [16, 40]])
    library.import_annotation(key, {
        "relative": relative, "width": 120, "height": 80, "file_size": len(payload),
        "annotations": [label.to_dict()], "processed": True, "reviewed": True, "warning": "",
    })
    assert library.finish(key) == {"id": key}
    assert library.catalog() == [{"id": key, "name": args["name"], "count": 2}]
    project = ProjectLibrary(library.storage, None).open(key)
    assert project.load(relative)["annotations"] == [label]
    assert project.load(relative)["reviewed"]
    assert not project.load("20261124/a.jpg")["processed"]
    other = library.begin({"name": "另一批", "classes": ["rock"], "count": 1})
    library.upload(other, "different.jpg", BytesIO(payload), len(payload))
    library.finish(other)
    assert library.open(other).classes == ["rock"]
    assert library.open(key).images == ["20261123/a.jpg", "20261124/a.jpg"]


@pytest.mark.parametrize("augmentation_count", [0, 3])
def test_web_export_zip_contains_portable_yolo_dataset(tmp_path, monkeypatch, augmentation_count):
    import yaml

    source = tmp_path / "images"
    write_image(source / "one/a.jpg")
    write_image(source / "two/a.png")
    project = Project.create(source, tmp_path / "project", ["stone"])
    for name in project.images:
        project.save(name, [Annotation([[2, 2], [20, 2], [16, 40]])], 120, 80, reviewed=True, processed=True)
    monkeypatch.setattr("makelabel.web_workspace.tempfile.tempdir", str(tmp_path))
    job = WebJob("test-job")
    result = export_archive(project, .2, True, True, job, lambda _: None,
                            augmentation_count=augmentation_count, augmentation_mode="grid")
    assert result["train"] == 1 + augmentation_count
    assert result["val"] == 1
    with ZipFile(job.archive) as archive:
        assert archive.testzip() is None
        config = yaml.safe_load(archive.read("data.yaml"))
        assert "path" not in config
        assert config["train"] == "images/train"
        assert len([name for name in archive.namelist() if name.endswith(".txt")]) == 2 + augmentation_count
        manifest = json.loads(archive.read("manifest.json"))
        enhanced = [row for row in manifest["files"] if "augmentation" in row]
        assert len(enhanced) == augmentation_count
        for row in enhanced:
            assert row["exported"].startswith("images/train/")
            assert row["augmentation"]["effect"] == "grid"


def test_local_backup_keeps_pending_labels_and_matches_uploaded_images(tmp_path):
    source = tmp_path / "source"
    relative = "batch/sample.jpg"
    write_image(source / relative)
    project = Project.create(source, tmp_path / "project", ["stone"])
    annotation = Annotation([[2, 2], [20, 2], [16, 40]])
    project.save(relative, [annotation], 120, 80, reviewed=False, processed=True)

    job = WebJob("test-backup")
    result = backup_project(project, False, job, lambda _: None, tmp_path)
    assert result["images"] == 1
    with ZipFile(job.archive) as archive:
        assert archive.testzip() is None
        file = json.loads(archive.read("manifest.json"))["files"][0]
        assert file["image"] == relative and file["archive_image"] is None
        assert not file["reviewed"]
        assert archive.read("labels/batch/sample.txt").decode().splitlines() == [annotation.yolo_line(120, 80, 1)]
        assert json.loads(archive.read(file["annotation"]))["annotations"] == [annotation.to_dict()]

    full = WebJob("test-full-backup")
    backup_project(project, True, full, lambda _: None, tmp_path)
    library = ProjectLibrary(tmp_path / "restore", None)
    key = library.begin({"name": "恢复测试", "classes": ["stone"], "count": 1})
    with ZipFile(full.archive) as archive:
        file = json.loads(archive.read("manifest.json"))["files"][0]
        image = archive.read(file["archive_image"])
        assert image == (source / relative).read_bytes()
        library.upload(key, relative, BytesIO(image), len(image))
        library.import_annotation(key, json.loads(archive.read(file["annotation"])))
    library.finish(key)
    restored = library.open(key).load(relative)
    assert not restored["reviewed"]
    assert restored["annotations"] == [annotation]
