import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from makelabel.domain import Annotation, History, parse_yolo
from makelabel.augmentation import EFFECTS
from makelabel.project import Project, read_image


def write_image(path, width=120, height=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, np.zeros((height, width, 3), dtype=np.uint8))
    assert success
    encoded.tofile(str(path))


@pytest.fixture
def project(tmp_path):
    source = tmp_path / "原始图片"
    write_image(source / "a" / "same.jpg")
    write_image(source / "b" / "same.png")
    write_image(source / "c" / "negative.png")
    return Project.create(source, tmp_path / "项目", ["stone", "other"])


def shape():
    return Annotation([[10, 10], [100, 10], [90, 60], [12, 70]], class_id=1)


def test_yolo_roundtrip_and_invalid_geometry():
    annotation = shape()
    restored = parse_yolo(annotation.yolo_line(120, 80, 2), 120, 80, 2)[0]
    assert np.allclose(restored.points, annotation.points)
    assert restored.class_id == 1
    with pytest.raises(ValueError, match="检测框"):
        parse_yolo("0 0.5 0.5 0.2 0.2", 120, 80, 2)
    for text in ("0 nan 0 1 0 0 1", "0 -0.1 0 1 0 0 1", "2 0 0 1 0 0 1", "0 0 0 1 1 1 0 0 1"):
        with pytest.raises(ValueError):
            parse_yolo(text, 120, 80, 2)


def test_save_reopen_source_is_untouched_and_invalid_save_keeps_old(project):
    relative = project.images[0]
    original = project.image_path(relative).read_bytes()
    project.save(relative, [shape()], 120, 80, reviewed=True, processed=True)
    reopened = Project(project.directory)
    assert reopened.load(relative)["annotations"][0].points == shape().points
    invalid = Annotation([[0, 0], [10, 10], [10, 0], [0, 10]])
    with pytest.raises(ValueError):
        project.save(relative, [invalid], 120, 80, reviewed=False, processed=True)
    assert reopened.load(relative)["reviewed"]
    assert project.image_path(relative).read_bytes() == original


def test_changed_source_is_rejected_before_loading_or_saving(project):
    relative = project.images[0]
    path = project.image_path(relative)
    stamp = path.stat().st_mtime_ns, path.stat().st_size
    project.save(relative, [shape()], 120, 80, reviewed=False, processed=True)
    write_image(path, width=121)
    with pytest.raises(ValueError, match="变化"):
        project.load(relative)
    with pytest.raises(ValueError, match="修改"):
        project.save(relative, [shape()], 120, 80, reviewed=False, processed=True, expected_stamp=stamp)


def test_export_unique_names_negative_and_review_filter(project, tmp_path):
    for relative in project.images:
        project.save(relative, [] if "negative" in relative else [shape()], 120, 80,
                     reviewed=True, processed=True)
    destination = tmp_path / "dataset"
    counts = project.export_dataset(destination)
    assert counts["train"] + counts["val"] == 3
    assert counts["objects"] == 2
    image_paths = list((destination / "images").rglob("*.png"))
    assert len({p.stem for p in image_paths}) == 3
    labels = list((destination / "labels").rglob("*.txt"))
    assert sum(not p.read_text() for p in labels) == 1
    for path in image_paths:
        assert read_image(path).shape == (80, 120, 3)
        label = destination / "labels" / path.parent.name / (path.stem + ".txt")
        parse_yolo(label.read_text(), 120, 80, 2)
    data = yaml.safe_load((destination / "data.yaml").read_text())
    assert data["names"] == {0: "stone", 1: "other"}
    with pytest.raises(ValueError, match="已存在"):
        project.export_dataset(destination)


def test_unreviewed_excluded_and_cancelled_export_cleans_only_staging(project, tmp_path):
    for i, relative in enumerate(project.images):
        project.save(relative, [shape()], 120, 80, reviewed=i < 2, processed=True)
    counts = project.export_dataset(tmp_path / "reviewed")
    assert counts["train"] + counts["val"] == 2
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("keep")
    with pytest.raises(InterruptedError):
        project.export_dataset(tmp_path / "cancelled", cancelled=lambda: True)
    assert not (tmp_path / "cancelled").exists()
    assert not list(tmp_path.glob(".makelabel-export-*"))
    assert unrelated.read_text() == "keep"


def test_pixel_export_keeps_duplicates_together_and_reuses_training_labels(tmp_path):
    source = tmp_path / "source"
    gradient = np.broadcast_to(np.linspace(35, 210, 120, dtype=np.uint8)[None, :, None], (80, 120, 3))
    for name, image in (("a/frame.png", gradient), ("b/copy.png", gradient), ("c/other.png", 255 - gradient)):
        path = source / name
        path.parent.mkdir(parents=True)
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        path.write_bytes(encoded.tobytes())
    project = Project.create(source, tmp_path / "workbench", ["stone", "other"])
    for name in project.images:
        project.save(name, [] if name == "b/copy.png" else [shape()], 120, 80, reviewed=True, processed=True)
    destination = tmp_path / "augmented"
    events = []
    counts = project.export_dataset(destination, group_by_capture=False, augmentation_count=5, progress=events.append)
    records = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))["files"]
    originals = {row["source"]: Path(row["exported"]) for row in records if "augmentation" not in row}
    assert originals["a/frame.png"].parent == originals["b/copy.png"].parent
    assert originals["a/frame.png"].parent != originals["c/other.png"].parent
    training_sources = [source for source, exported in originals.items() if exported.parent.name == "train"]
    assert counts["augmented"] == 5 * len(training_sources)
    assert counts["train"] == 6 * len(training_sources)
    assert (events[-1]["completed"], events[-1]["total"]) == (len(records), len(records))
    for source in training_sources:
        original = originals[source]
        enhanced = [row for row in records if row["source"] == source and "augmentation" in row]
        assert [row["augmentation"]["effect"] for row in enhanced] == list(EFFECTS)
        for row in enhanced:
            exported = Path(row["exported"])
            assert exported.parent.name == "train"
            label = destination / "labels/train" / exported.with_suffix(".txt").name
            original_label = destination / "labels/train" / original.with_suffix(".txt").name
            assert label.read_bytes() == original_label.read_bytes()
            pixels = read_image(destination / exported)
            assert pixels.shape == (80, 120, 3)
            assert not np.array_equal(pixels, read_image(destination / original))

    with pytest.raises(InterruptedError):
        project.export_dataset(tmp_path / "cancelled-aug", augmentation_count=5,
                               progress=lambda value: events.append(value), cancelled=lambda: len(events) > len(records))
    assert not (tmp_path / "cancelled-aug").exists()
    assert not list(tmp_path.glob(".makelabel-export-*"))


def test_projects_and_exports_cannot_be_inside_source(project):
    with pytest.raises(ValueError):
        Project.create(project.source, project.source / "workspace", ["stone"])
    with pytest.raises(ValueError):
        project.export_dataset(project.source / "dataset")
    with pytest.raises(ValueError):
        project.image_path("../outside.jpg")


def test_history_is_deep_and_review_state_is_undoable():
    annotations = [shape()]
    history = History(annotations)
    history.push(annotations, True)
    annotations[0].points[0][0] = 15
    history.push(annotations, False)
    restored, reviewed = history.restore(-1)
    assert reviewed and restored[0].points[0][0] == 10
    restored[0].points[0][0] = 999
    restored, reviewed = history.restore(-1)
    assert not reviewed and restored[0].points[0][0] == 10
    restored, reviewed = history.restore(1)
    assert reviewed
