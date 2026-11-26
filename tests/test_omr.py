"""Unit and computer-vision pipeline tests for omr.py and sheet_generator.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from omr import OMRProcessingError, evaluate_omr_sheet
from sheet_generator import (
    compute_sheet_layout,
    generate_omr_pdf,
    render_synthetic_omr_image,
)

SAMPLE_KEY: dict[str, str] = {
    "1": "A", "2": "C", "3": "B", "4": "D", "5": "A",
    "6": "B", "7": "C", "8": "D", "9": "B", "10": "A",
    "11": "D", "12": "C", "13": "A", "14": "B", "15": "D",
    "16": "C", "17": "A", "18": "D", "19": "B", "20": "C",
}


def _save_bgr(path: Path, image: np.ndarray) -> Path:
    success, encoded = cv2.imencode(".png", image)
    assert success
    path.write_bytes(encoded.tobytes())
    return path


def test_compute_sheet_layout_configurable():
    default_layout = compute_sheet_layout()
    assert default_layout.num_questions == 20
    assert default_layout.options == ("A", "B", "C", "D")
    assert len(default_layout.bubbles) == 80

    custom_layout = compute_sheet_layout(num_questions=30, options=("A", "B", "C", "D", "E"))
    assert custom_layout.num_questions == 30
    assert len(custom_layout.bubbles) == 150


def test_generate_omr_pdf_creates_valid_pdf(tmp_path: Path):
    pdf_path = tmp_path / "sheet.pdf"
    result_path = generate_omr_pdf(pdf_path)
    assert result_path.exists()
    data = result_path.read_bytes()
    assert data.startswith(b"%PDF-")
    assert len(data) > 2000


def test_evaluate_all_correct_answers(tmp_path: Path):
    img = render_synthetic_omr_image(answers=SAMPLE_KEY)
    img_path = _save_bgr(tmp_path / "all_correct.png", img)

    result = evaluate_omr_sheet(img_path, SAMPLE_KEY)

    assert result["total_questions"] == 20
    assert result["correct_count"] == 20
    assert result["incorrect_count"] == 0
    assert result["unanswered_count"] == 0
    assert result["multiple_marked_count"] == 0
    assert result["total_marks"] == 20
    assert result["percentage"] == 100.0


def test_evaluate_mixed_correct_incorrect_blank_and_multiple(tmp_path: Path):
    student_marks: dict[int, str | list[str]] = {
        int(k): v for k, v in SAMPLE_KEY.items()
    }
    # Q1, Q2 -> incorrect
    student_marks[1] = "D"
    student_marks[2] = "A"
    # Q3, Q4 -> unanswered (blank)
    student_marks[3] = ""
    student_marks[4] = ""
    # Q5, Q6 -> multiple marked (flagged for review)
    student_marks[5] = ["A", "C"]
    student_marks[6] = ["B", "D"]

    img = render_synthetic_omr_image(answers=student_marks)
    img_path = _save_bgr(tmp_path / "mixed.png", img)

    result = evaluate_omr_sheet(img_path, SAMPLE_KEY)

    assert result["correct_count"] == 14
    assert result["incorrect_count"] == 2
    assert result["unanswered_count"] == 2
    assert result["multiple_marked_count"] == 2
    assert result["total_marks"] == 14
    assert result["percentage"] == 70.0

    by_q = {row["question"]: row for row in result["question_results"]}
    assert by_q[1]["status"] == "incorrect"
    assert by_q[1]["detected_display"] == "D"
    assert by_q[3]["status"] == "unanswered"
    assert by_q[5]["status"] == "multiple_marked"
    assert by_q[5]["flagged_for_review"] is True
    assert by_q[5]["marks"] == config.MARKS_MULTIPLE
    assert set(by_q[5]["marked_options"]) == {"A", "C"}


def test_evaluate_rotated_perspective_and_uneven_lighting(tmp_path: Path):
    """Simulate a real camera photo with rotation, perspective tilt, and shadow gradient."""
    sheet = render_synthetic_omr_image(answers=SAMPLE_KEY)
    sh, sw = sheet.shape[:2]

    # Place sheet onto a darker table background with padding
    canvas_w, canvas_h = sw + 260, sh + 260
    scene = np.full((canvas_h, canvas_w, 3), 65, dtype=np.uint8)

    src_quad = np.array(
        [[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]],
        dtype=np.float32,
    )
    # Apply perspective trapezoid + slight rotation
    dst_quad = np.array(
        [[150, 95], [sw + 100, 140], [sw + 145, sh + 115], [95, sh + 85]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped_sheet = cv2.warpPerspective(
        sheet, M, (canvas_w, canvas_h), borderValue=(65, 65, 65)
    )

    # Apply uneven lighting gradient across the scene
    x_grad = np.linspace(0.75, 1.0, canvas_w, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(1.0, 0.80, canvas_h, dtype=np.float32)[:, None, None]
    lit_scene = np.clip(warped_sheet.astype(np.float32) * x_grad * y_grad, 0, 255).astype(
        np.uint8
    )

    img_path = _save_bgr(tmp_path / "tilted_camera.png", lit_scene)
    result = evaluate_omr_sheet(img_path, SAMPLE_KEY)

    assert result["correct_count"] == 20
    assert result["total_marks"] == 20
    assert result["percentage"] == 100.0


def test_evaluate_light_pencil_marks(tmp_path: Path):
    img = render_synthetic_omr_image(answers=SAMPLE_KEY, fill_style="light")
    img_path = _save_bgr(tmp_path / "pencil.png", img)

    result = evaluate_omr_sheet(img_path, SAMPLE_KEY)
    assert result["correct_count"] == 20
    assert result["total_marks"] == 20


def test_unrecognizable_sheet_raises_error_instead_of_guessing(tmp_path: Path):
    blank_img = np.full((1000, 800, 3), 245, dtype=np.uint8)
    blank_path = _save_bgr(tmp_path / "no_markers.png", blank_img)

    with pytest.raises(OMRProcessingError, match="4 corner alignment markers"):
        evaluate_omr_sheet(blank_path, SAMPLE_KEY)


def test_missing_image_file_raises_error(tmp_path: Path):
    with pytest.raises(OMRProcessingError):
        evaluate_omr_sheet(tmp_path / "does_not_exist.png", SAMPLE_KEY)


def test_cropped_marker_raises_error_instead_of_guessing(tmp_path: Path):
    img = render_synthetic_omr_image(answers=SAMPLE_KEY)
    # Cover the bottom-right alignment marker so only 3 markers remain
    h, w = img.shape[:2]
    img[int(h * 0.85):, int(w * 0.80):] = 255
    cropped_path = _save_bgr(tmp_path / "missing_marker.png", img)

    with pytest.raises(OMRProcessingError, match="4 corner alignment markers"):
        evaluate_omr_sheet(cropped_path, SAMPLE_KEY)


def test_evaluate_jpeg_compressed_sheet(tmp_path: Path):
    img = render_synthetic_omr_image(answers=SAMPLE_KEY)
    jpg_path = tmp_path / "sheet.jpg"
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    jpg_path.write_bytes(encoded.tobytes())

    result = evaluate_omr_sheet(jpg_path, SAMPLE_KEY)
    assert result["correct_count"] == 20
    assert result["percentage"] == 100.0


def test_pdf_and_image_geometry_consistency():
    from sheet_generator import (
        FRAME_BOTTOM_PT,
        FRAME_HEIGHT_PT,
        FRAME_LEFT_PT,
        FRAME_RIGHT_PT,
        FRAME_TOP_PT,
        FRAME_WIDTH_PT,
        _uv_to_pdf_pt,
    )

    layout = compute_sheet_layout()
    # Canonical warp aspect ratio must match A4 marker-frame aspect ratio within 0.1%
    pdf_aspect = FRAME_WIDTH_PT / FRAME_HEIGHT_PT
    warp_aspect = config.WARP_WIDTH / float(config.WARP_HEIGHT)
    assert abs(pdf_aspect - warp_aspect) < 0.001

    # Verify PDF corner mappings match exact marker frame boundaries
    assert _uv_to_pdf_pt(0.0, 0.0) == pytest.approx((FRAME_LEFT_PT, FRAME_TOP_PT))
    assert _uv_to_pdf_pt(1.0, 1.0) == pytest.approx((FRAME_RIGHT_PT, FRAME_BOTTOM_PT))

    # Every bubble must sit strictly inside the marker frame [0, 1] x [0, 1]
    for b in layout.bubbles:
        assert 0.05 < b.u < 0.95
        assert 0.25 < b.v < 0.96


def test_actual_sample_omr_sheet_and_key():
    import json

    sample_key = json.loads(
        (config.SAMPLE_FOLDER / "sample_answer_key.json").read_text(encoding="utf-8")
    )["answers"]
    sample_img = config.SAMPLE_FOLDER / "sample_omr.png"

    result = evaluate_omr_sheet(sample_img, sample_key)

    assert result["total_questions"] == 20
    assert result["correct_count"] == 16
    assert result["incorrect_count"] == 2
    assert result["unanswered_count"] == 1
    assert result["multiple_marked_count"] == 1
    assert result["total_marks"] == 16
    assert result["max_marks"] == 20
    assert result["percentage"] == 80.0


def test_rotation_correction_within_documented_limits(tmp_path: Path):
    sheet = render_synthetic_omr_image(answers=SAMPLE_KEY)
    h, w = sheet.shape[:2]

    # Expand canvas and rotate by 20 degrees (well within <45 deg documented limit)
    pad = 450
    canvas = np.full((h + pad * 2, w + pad * 2, 3), 240, dtype=np.uint8)
    canvas[pad : pad + h, pad : pad + w] = sheet
    ch, cw = canvas.shape[:2]

    rot_mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), 20.0, 1.0)
    rotated = cv2.warpAffine(canvas, rot_mat, (cw, ch), borderValue=(240, 240, 240))
    rot_path = _save_bgr(tmp_path / "rotated_20deg.png", rotated)

    result = evaluate_omr_sheet(rot_path, SAMPLE_KEY)
    assert result["correct_count"] == 20
    assert result["percentage"] == 100.0


