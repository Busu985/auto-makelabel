import numpy as np
from shapely.geometry import Polygon

from makelabel.inference import Candidate, polygons_from_mask, select_candidates, windows


def candidate(points, confidence=0.8, partial=False):
    polygon = Polygon(points)
    return Candidate(np.array([*polygon.bounds, confidence, 0]), polygon, partial, 1)


def test_windows_cover_edges_and_small_image():
    assert windows(100, 80, 1024, 0.25) == [(0, 0, 100, 80)]
    tiles = windows(2500, 1300, 1024, 0.25)
    coverage = np.zeros((1300, 2500), dtype=bool)
    for x1, y1, x2, y2 in tiles:
        coverage[y1:y2, x1:x2] = True
    assert coverage.all()


def test_contour_dedup_does_not_merge_adjacent_stones():
    complete = candidate([(0, 0), (20, 0), (20, 20), (0, 20)])
    duplicate = candidate([(1, 0), (20, 0), (20, 20), (1, 20)], 0.6)
    partial = candidate([(0, 0), (5, 0), (5, 20), (0, 20)], 0.99, True)
    adjacent = candidate([(21, 0), (30, 0), (30, 20), (21, 20)])
    selected = select_candidates([partial, duplicate, complete, adjacent], 0.55)
    assert len(selected) == 2
    assert any(c is complete for c in selected)
    assert any(c is adjacent for c in selected)


def test_mask_extraction_keeps_separate_regions_and_flags_review():
    mask = np.zeros((80, 100), dtype=bool)
    mask[10:30, 10:30] = True
    mask[50:70, 60:80] = True
    annotations = polygons_from_mask(mask, 0, "sam-prompt")
    assert len(annotations) == 2
    for annotation in annotations:
        annotation.validate(100, 80, 1)
        assert annotation.warning
    assert polygons_from_mask(np.zeros((80, 100), dtype=bool), 0, "sam-prompt") == []


def test_mask_extraction_preserves_regions_joined_only_on_a_diagonal():
    mask = np.zeros((80, 100), dtype=bool)
    mask[10:26, 10:26] = True
    mask[26:44, 26:44] = True

    annotations = polygons_from_mask(mask, 0, "sam-auto", 0.9)

    assert len(annotations) == 2
    for annotation in annotations:
        annotation.validate(100, 80, 1)
        assert annotation.source == "sam-auto"
        assert annotation.confidence == 0.9
        assert annotation.warning
    assert {Polygon(a.points).bounds for a in annotations} == {
        (10, 10, 25, 25),
        (26, 26, 43, 43),
    }
