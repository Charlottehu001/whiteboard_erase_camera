"""Tests of the camera pipeline on synthetic images with known ground truth."""
from dataclasses import replace

import numpy as np
import pytest

from whiteboard_camera import (
    BoardConfig,
    RectificationError,
    WhiteboardInspector,
    camera_info_for_image,
    draw_camera_view,
    save_camera_info,
)
from whiteboard_camera.rectify import apply_homography, detect_markers, estimate_homography
from whiteboard_camera.regions import circles_cover, mask_to_circles
from whiteboard_camera.synthetic import (
    Smear,
    Stroke,
    demo_strokes,
    ground_truth_mask,
    look_at_camera,
    render_scene,
)

CFG = BoardConfig()
CAMERA = look_at_camera(CFG, tilt_x_deg=12.0, tilt_y_deg=-18.0)
GLARE = {"center": (700, 330), "sigma": (500.0, 35.0), "angle_deg": 70.0, "amplitude": 170.0}


def recall(mask, truth):
    return (mask & truth).sum() / truth.sum()


def dilate(mask, px):
    import cv2

    kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


@pytest.mark.parametrize("y_axis_up", [False, True])
@pytest.mark.parametrize("tilt", [(0.0, 0.0), (12.0, -18.0), (-15.0, 25.0)])
def test_homography_matches_true_camera(y_axis_up, tilt):
    cfg = replace(CFG, y_axis_up=y_axis_up)
    camera = look_at_camera(cfg, tilt_x_deg=tilt[0], tilt_y_deg=tilt[1])
    image = render_scene(cfg, camera)
    detections = detect_markers(image, cfg)
    assert sorted(detections) == [0, 1, 2, 3]
    H, rms = estimate_homography(detections, cfg)
    assert rms < 0.5

    xs, ys = np.meshgrid(np.linspace(cfg.x_min, cfg.x_max, 7), np.linspace(cfg.y_min, cfg.y_max, 5))
    board_pts = np.column_stack([xs.ravel(), ys.ravel()])
    pixels = apply_homography(camera.board_to_image(cfg), board_pts)
    error_mm = np.linalg.norm(apply_homography(H, pixels) - board_pts, axis=1)
    assert error_mm.max() < 0.5, f"max position error {error_mm.max():.2f} mm"


def test_clean_board_reports_no_ink():
    for seed in range(5):
        result = WhiteboardInspector(CFG).inspect(render_scene(CFG, CAMERA, seed=seed))
        assert result.ink_present is False
        assert result.regions == []
        assert result.unobserved_fraction < 0.01


def test_drawing_is_found_and_covered():
    strokes = demo_strokes(CFG)
    truth = ground_truth_mask(CFG, strokes)
    result = WhiteboardInspector(CFG).inspect(render_scene(CFG, CAMERA, strokes))
    assert result.ink_present is True
    assert recall(result.ink_mask, truth) > 0.9
    # No ink reported far away from real ink (2 mm tolerance for blur).
    assert not (result.ink_mask & ~dilate(truth, int(2 * CFG.px_per_mm))).any()
    # The circles cover all the real ink.
    assert recall(circles_cover(truth, result.regions, CFG), truth) > 0.98


@pytest.mark.parametrize("color", ["red", "green", "blue", "black"])
def test_every_pen_colour_is_detected(color):
    stroke = Stroke([(60.0, 100.0), (240.0, 100.0)], color)
    truth = ground_truth_mask(CFG, [stroke])
    result = WhiteboardInspector(CFG).inspect(render_scene(CFG, CAMERA, [stroke]))
    assert recall(result.ink_mask, truth) > 0.9


def test_region_coordinates_are_in_board_millimetres():
    for y_axis_up in (False, True):
        cfg = replace(CFG, y_axis_up=y_axis_up)
        camera = look_at_camera(cfg, tilt_x_deg=12.0, tilt_y_deg=-18.0)
        dot = Stroke([(70.0, 50.0), (72.0, 50.0)], "black", width_mm=6.0)
        result = WhiteboardInspector(cfg).inspect(render_scene(cfg, camera, [dot]))
        assert len(result.regions) == 1
        x, y, r = result.regions[0]
        assert abs(x - 71.0) < 1.0 and abs(y - 50.0) < 1.0
        assert 3.0 < r < 6.5


def test_glare_is_not_ink_and_is_reported_unobserved():
    result = WhiteboardInspector(CFG).inspect(render_scene(CFG, CAMERA, glare=GLARE))
    assert result.ink_present is False
    assert result.unobserved_fraction > 0.01


def test_drawing_outside_glare_is_still_found():
    strokes = demo_strokes(CFG)
    truth = ground_truth_mask(CFG, strokes)
    result = WhiteboardInspector(CFG).inspect(render_scene(CFG, CAMERA, strokes, glare=GLARE))
    visible_truth = truth & ~dilate(result.unobserved_mask, 6)
    assert recall(result.ink_mask, visible_truth) > 0.85
    assert not (result.ink_mask & ~dilate(truth, int(2 * CFG.px_per_mm))).any()


def test_reference_image_finds_broad_faint_residue():
    smear = Smear((150.0, 100.0), 45.0, "red", alpha=0.3)
    truth = ground_truth_mask(CFG, smears=[smear])
    image = render_scene(CFG, CAMERA, smears=[smear], seed=1)

    blank = WhiteboardInspector(CFG)
    reference, *_ = blank.rectify(render_scene(CFG, CAMERA, seed=2))
    with_reference = WhiteboardInspector(CFG, reference).inspect(image)
    assert with_reference.ink_present is True
    assert recall(with_reference.ink_mask, truth) > 0.9

    # Documented limitation: without a reference, residue wider than the
    # background kernel is missed.
    without_reference = WhiteboardInspector(CFG).inspect(image)
    assert recall(without_reference.ink_mask, truth) < 0.5


def test_reference_image_cancels_static_glare():
    inspector = WhiteboardInspector(CFG)
    reference, *_ = inspector.rectify(render_scene(CFG, CAMERA, glare=GLARE, seed=2))
    strokes = demo_strokes(CFG)
    inspector = WhiteboardInspector(CFG, reference)
    assert inspector.inspect(render_scene(CFG, CAMERA, glare=GLARE, seed=3)).ink_present is False
    assert inspector.inspect(render_scene(CFG, CAMERA, strokes, glare=GLARE, seed=4)).ink_present is True


def test_hidden_markers():
    inspector = WhiteboardInspector(CFG)
    hidden = render_scene(CFG, CAMERA, demo_strokes(CFG), hide_markers=(1, 2))
    with pytest.raises(RectificationError):
        inspector.inspect(hidden)
    # After one good image at the same pose the homography is reused.
    assert inspector.inspect(render_scene(CFG, CAMERA)).homography_source == "markers"
    result = inspector.inspect(hidden)
    assert result.homography_source == "cached"
    assert result.ink_present is True
    # One hidden marker is tolerated outright.
    one_hidden = render_scene(CFG, CAMERA, hide_markers=(3,))
    assert WhiteboardInspector(CFG).inspect(one_hidden).homography_source == "markers"


def test_ignore_polygon_hides_the_gripper():
    stroke = Stroke([(60.0, 100.0), (240.0, 100.0)], "black")
    image = render_scene(CFG, CAMERA, [stroke])
    cfg = replace(CFG, image_ignore_polygons=(((0, 0), (1280, 0), (1280, 720), (0, 720)),))
    result = WhiteboardInspector(cfg).inspect(image)
    assert result.ink_present is False
    assert result.unobserved_fraction == 1.0


def test_circles_cover_every_ink_pixel():
    rng = np.random.default_rng(0)
    w, h = CFG.canvas_size
    for _ in range(20):
        mask = rng.random((h, w)) > 0.995
        circles = mask_to_circles(mask, CFG)
        assert (circles_cover(mask, circles, CFG) | ~mask).all()
        assert max(r for _, _, r in circles) <= CFG.cell_mm * np.sqrt(2) / 2 + 1.0
    assert mask_to_circles(np.zeros((h, w), bool), CFG) == []


def test_camera_view_is_drawn_with_and_without_a_located_board():
    inspector = WhiteboardInspector(CFG)
    for hidden in ((), (0, 1, 2, 3)):
        image = render_scene(CFG, CAMERA, hide_markers=hidden)
        view = draw_camera_view(image, inspector)
        assert view.shape[1] == image.shape[1] and view.shape[0] > image.shape[0]
    # The outline is drawn where the drawing area really is: its corner pixels change.
    image = render_scene(CFG, CAMERA)
    corner = apply_homography(CAMERA.board_to_image(CFG), [[CFG.x_min, CFG.y_min]])[0]
    u, v = int(round(corner[0])), int(round(corner[1])) + 28  # 28 px text bar on top
    view = draw_camera_view(image, inspector)
    assert tuple(view[v, u]) == (255, 200, 0)


def test_lens_data_is_stored_next_to_the_image(tmp_path):
    image_path = tmp_path / "photo.png"
    assert camera_info_for_image(image_path) == (None, None)
    save_camera_info(image_path.with_suffix(".json"), CAMERA.K, [0.1, -0.2, 0.0, 0.0, 0.05], 1280, 720)
    camera_matrix, dist_coeffs = camera_info_for_image(image_path)
    assert np.allclose(camera_matrix, CAMERA.K)
    assert np.allclose(dist_coeffs, [0.1, -0.2, 0.0, 0.0, 0.05])


def test_lens_distortion_is_corrected():
    import cv2

    # Distort a synthetic image the way a lens would, then check that the
    # pipeline with the lens data finds the board as well as without distortion.
    cfg = CFG
    image = render_scene(cfg, CAMERA, [Stroke([(70.0, 50.0), (72.0, 50.0)], "black", width_mm=6.0)])
    dist = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])
    h, w = image.shape[:2]
    # For every pixel of the distorted image: where it comes from in the ideal one.
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float32)
    ideal = cv2.undistortPoints(grid, CAMERA.K, dist, P=CAMERA.K).reshape(h, w, 2)
    distorted = cv2.remap(image, ideal[..., 0], ideal[..., 1], cv2.INTER_LINEAR, borderValue=(95, 100, 105))

    corrected = WhiteboardInspector(cfg).inspect(distorted, CAMERA.K, dist)
    assert corrected.reprojection_rms_mm < 0.5
    x, y, _ = corrected.regions[0]
    assert abs(x - 71.0) < 1.0 and abs(y - 50.0) < 1.0
    uncorrected = WhiteboardInspector(cfg).inspect(distorted)
    assert uncorrected.reprojection_rms_mm > corrected.reprojection_rms_mm


def test_spare_marker_with_the_same_id_is_ignored():
    import cv2

    # A second print of marker 0 lying outside the board, e.g. a spare sheet.
    image = render_scene(CFG, CAMERA)
    reference = WhiteboardInspector(CFG).inspect(image)
    spare = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, 70)
    for corner in ((1150, 30), (1150, 600), (30, 600)):
        with_spare = image.copy()
        y, x = corner[1], corner[0]
        with_spare[y - 12 : y + 82, x - 12 : x + 82] = 235  # white paper around it
        with_spare[y : y + 70, x : x + 70] = spare[..., None]
        assert len(cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters()
        ).detectMarkers(with_spare)[1]) == 5
        result = WhiteboardInspector(CFG).inspect(with_spare)
        assert result.reprojection_rms_mm < 0.5
        assert abs(result.reprojection_rms_mm - reference.reprojection_rms_mm) < 0.05


def test_boxes_cover_all_ink_and_separate_distant_drawings():
    from whiteboard_camera.regions import boxes_cover, mask_to_boxes

    # Two drawings far apart, each made of strokes close to each other.
    left = [Stroke([(30.0, 40.0), (90.0, 40.0)], "red"), Stroke([(30.0, 70.0), (90.0, 70.0)], "red")]
    right = [Stroke([(200.0, 120.0), (270.0, 170.0)], "blue")]
    truth = ground_truth_mask(CFG, left + right)
    result = WhiteboardInspector(CFG).inspect(render_scene(CFG, CAMERA, left + right))

    assert len(result.boxes) == 2
    assert (boxes_cover(result.ink_mask, result.boxes, CFG) | ~result.ink_mask).all()
    assert recall(boxes_cover(truth, result.boxes, CFG), truth) > 0.98
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = result.boxes
    # Left group: both strokes in one box, about 60 x 33 mm (30 mm apart, 3 mm wide).
    assert abs(ax0 - 28.5) < 2 and abs(ax1 - 91.5) < 2 and abs(ay0 - 38.5) < 2 and abs(ay1 - 71.5) < 2
    assert abs(bx0 - 198.5) < 2.5 and abs(bx1 - 271.5) < 2.5 and abs(by0 - 118.5) < 2.5 and abs(by1 - 171.5) < 2.5
    # Far less than the whole board has to be wiped.
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in result.boxes)
    assert area < 0.15 * (CFG.x_max - CFG.x_min) * (CFG.y_max - CFG.y_min)
    assert result.to_dict()["boxes"] == [list(b) for b in result.boxes]


def test_boxes_merge_gap_and_empty_board():
    from whiteboard_camera.regions import mask_to_boxes

    w, h = CFG.canvas_size
    mask = np.zeros((h, w), bool)
    assert mask_to_boxes(mask, CFG) == []
    s = CFG.px_per_mm
    mask[int(20 * s) : int(30 * s), int(20 * s) : int(30 * s)] = True       # blob A
    mask[int(20 * s) : int(30 * s), int(50 * s) : int(60 * s)] = True       # 20 mm right of A
    mask[int(120 * s) : int(130 * s), int(20 * s) : int(30 * s)] = True     # 90 mm below A
    assert len(mask_to_boxes(mask, replace(CFG, merge_gap_mm=40.0))) == 2    # A and its neighbour share a box
    assert len(mask_to_boxes(mask, replace(CFG, merge_gap_mm=10.0))) == 3
    assert len(mask_to_boxes(mask, replace(CFG, merge_gap_mm=200.0))) == 1
    merged = mask_to_boxes(mask, replace(CFG, merge_gap_mm=40.0))[0]
    assert merged == (20.0, 20.0, 60.0, 30.0)
    # With the y axis pointing up the same pixels give boxes with y_min < y_max too.
    for x0, y0, x1, y1 in mask_to_boxes(mask, replace(CFG, y_axis_up=True)):
        assert x0 < x1 and y0 < y1


def test_overlapping_boxes_are_merged():
    from whiteboard_camera.regions import mask_to_boxes

    # An L shape and a dot inside its bounding box but far from the ink: the
    # boxes of the two groups would overlap, so they must come back as one.
    w, h = CFG.canvas_size
    s = CFG.px_per_mm
    mask = np.zeros((h, w), bool)
    mask[int(20 * s) : int(170 * s), int(20 * s) : int(24 * s)] = True
    mask[int(166 * s) : int(170 * s), int(20 * s) : int(170 * s)] = True
    mask[int(40 * s) : int(44 * s), int(140 * s) : int(144 * s)] = True
    boxes = mask_to_boxes(mask, replace(CFG, merge_gap_mm=20.0))
    assert boxes == [(20.0, 20.0, 170.0, 170.0)]


def test_custom_region_limits_the_inspection():
    from whiteboard_camera.regions import boxes_cover

    left = [Stroke([(30.0, 40.0), (90.0, 40.0)], "red")]
    right = [Stroke([(200.0, 120.0), (270.0, 170.0)], "blue")]
    image = render_scene(CFG, CAMERA, left + right)
    inspector = WhiteboardInspector(CFG)

    whole = inspector.inspect(image)
    assert whole.roi is None and len(whole.boxes) == 2

    # Rectangle around the left drawing only: the right one is ignored.
    result = inspector.inspect(image, roi=(10.0, 20.0, 120.0, 70.0))
    assert result.ink_present is True
    assert len(result.boxes) == 1 and result.boxes[0][2] < 100
    assert all(x < 100 for x, _, _ in result.regions)
    assert result.to_dict()["roi"] == [[10.0, 20.0], [120.0, 20.0], [120.0, 70.0], [10.0, 70.0]]

    # Region on a clean part of the board: clean, although there is ink elsewhere.
    clean = inspector.inspect(image, roi=(120.0, 20.0, 190.0, 100.0))
    assert clean.ink_present is False and clean.regions == [] and clean.boxes == []

    # Corner order does not matter, and a region may stick out of the drawing area.
    swapped = inspector.inspect(image, roi=(120.0, 70.0, -50.0, 20.0))
    assert swapped.boxes == result.boxes

    # Polygon (triangle) around the right drawing.
    triangle = inspector.inspect(image, roi=[(180.0, 100.0), (290.0, 100.0), (290.0, 190.0)])
    assert triangle.ink_present is True and all(x > 180 for x, _, _ in triangle.regions)
    assert not (triangle.ink_mask & ~triangle.roi_mask).any()

    # A stroke crossing the border is reported only up to the border.
    cut = inspector.inspect(image, roi=(10.0, 20.0, 60.0, 70.0))
    assert cut.ink_present is True and cut.boxes[0][2] <= 60.0 + 1.0 / CFG.px_per_mm  # one pixel


def test_custom_region_unobserved_fraction_and_errors():
    image = render_scene(CFG, CAMERA, glare=GLARE)
    inspector = WhiteboardInspector(CFG)
    whole = inspector.inspect(image)
    assert whole.unobserved_fraction > 0.01
    # A region away from the glare is fully observed; one inside it is mostly not.
    ys, xs = np.nonzero(whole.unobserved_mask)
    cx, cy = xs.mean() / CFG.px_per_mm, ys.mean() / CFG.px_per_mm
    assert inspector.inspect(image, roi=(cx - 4, cy - 4, cx + 4, cy + 4)).unobserved_fraction > 0.5
    free = ~whole.unobserved_mask
    fy, fx = np.argwhere(free[20:60, 20:60])[0] + 20
    assert inspector.inspect(image, roi=(fx / 2 - 2, fy / 2 - 2, fx / 2 + 2, fy / 2 + 2)).unobserved_fraction < 0.2

    for bad in [(1000.0, 1000.0, 1100.0, 1100.0), (10.0, 10.0, 10.0, 50.0), (1.0, 2.0, 3.0), [(0, 0), (1, float("nan")), (2, 2)]]:
        with pytest.raises(ValueError):
            inspector.inspect(image, roi=bad)
    # Empty region = whole drawing area.
    assert inspector.inspect(image, roi=[]).roi is None
