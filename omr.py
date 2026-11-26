"""OpenCV OMR image processing and evaluation pipeline.

Pipeline stages:
1. Read uploaded image safely (BGR).
2. Convert to grayscale and apply Gaussian blur.
3. Threshold and locate the 4 corner alignment markers.
4. Validate marker geometry and apply perspective warp to canonical space.
5. Apply adaptive thresholding on the warped sheet to isolate dark pen/pencil marks.
6. Sample each bubble's inner circular region using coordinates from
   ``sheet_generator.compute_sheet_layout()`` and compute its filled-pixel ratio.
7. Classify each question as single-marked, unanswered, or multiple-marked.
8. Compare detected answers against the active answer key and compute score.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

import config
from sheet_generator import SheetLayout, compute_sheet_layout


class OMRProcessingError(Exception):
    """Raised when an uploaded OMR image cannot be reliably aligned or evaluated."""


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image file into a BGR NumPy array (supports Unicode file paths)."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise OMRProcessingError("Uploaded image file could not be found.")

    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise OMRProcessingError("Failed to decode the uploaded image.") from exc

    if image is None or image.size == 0:
        raise OMRProcessingError(
            "Unable to read image data. Please upload a valid JPG, JPEG, or PNG file."
        )
    return image


def order_corner_points(points: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)  # y - x

    ordered[0] = pts[np.argmin(sums)]   # Top-Left: smallest x + y
    ordered[2] = pts[np.argmax(sums)]   # Bottom-Right: largest x + y
    ordered[1] = pts[np.argmin(diffs)]  # Top-Right: smallest y - x
    ordered[3] = pts[np.argmax(diffs)]  # Bottom-Left: largest y - x
    return ordered


def _is_square_contour(
    contour: np.ndarray,
    min_area: float,
    max_area: float,
    min_extent: float = 0.60,
    require_quad_vertices: bool = False,
) -> tuple[bool, tuple[float, float], float]:
    """Return (is_square, (cx, cy), area) if contour resembles a square marker."""
    area = cv2.contourArea(contour)
    if area < min_area or area > max_area:
        return False, (0.0, 0.0), 0.0

    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return False, (0.0, 0.0), 0.0

    aspect = w / float(h)
    if not (config.MARKER_MIN_ASPECT <= aspect <= config.MARKER_MAX_ASPECT):
        return False, (0.0, 0.0), 0.0

    extent = area / float(w * h)
    if extent < min_extent:
        return False, (0.0, 0.0), 0.0

    if require_quad_vertices:
        peri = cv2.arcLength(contour, True)
        if peri <= 0:
            return False, (0.0, 0.0), 0.0
        approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
        if len(approx) != 4:
            return False, (0.0, 0.0), 0.0

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return False, (0.0, 0.0), 0.0
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])
    return True, (cx, cy), float(area)


def _find_nested_markers(binary_inv: np.ndarray, img_area: float) -> list[tuple[float, float, float]]:
    """Detect concentric 3-level square fiducial markers using contour hierarchy."""
    contours, hierarchy = cv2.findContours(
        binary_inv, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(contours) == 0:
        return []

    hier = hierarchy[0]  # shape (N, 4): [next, prev, first_child, parent]
    min_outer_area = max(60.0, img_area * 0.00012)
    max_outer_area = img_area * 0.04

    candidates: list[tuple[float, float, float]] = []
    for idx, contour in enumerate(contours):
        child_idx = int(hier[idx][2])
        if child_idx == -1:
            continue
        grandchild_idx = int(hier[child_idx][2])
        if grandchild_idx == -1:
            continue

        ok_outer, c_outer, a_outer = _is_square_contour(
            contour, min_outer_area, max_outer_area, min_extent=0.60
        )
        if not ok_outer:
            continue

        ok_mid, c_mid, a_mid = _is_square_contour(
            contours[child_idx], a_outer * 0.15, a_outer * 0.70, min_extent=0.58
        )
        if not ok_mid:
            continue

        ok_inner, c_inner, a_inner = _is_square_contour(
            contours[grandchild_idx], a_mid * 0.08, a_mid * 0.65, min_extent=0.55
        )
        if not ok_inner:
            continue

        # Centers of outer and inner squares must nearly coincide
        outer_side = np.sqrt(a_outer)
        dist = float(np.hypot(c_outer[0] - c_inner[0], c_outer[1] - c_inner[1]))
        if dist > outer_side * 0.25:
            continue

        # Score candidate by area closeness to expected ratio & concentricity
        score = a_outer / (1.0 + dist)
        candidates.append((c_outer[0], c_outer[1], score))

    return candidates


def _find_solid_square_markers(
    binary_inv: np.ndarray, img_shape: tuple[int, int]
) -> list[tuple[float, float, float]]:
    """Fallback detector for solid dark square corner markers."""
    h, w = img_shape
    img_area = float(h * w)
    contours, _ = cv2.findContours(
        binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = max(80.0, img_area * 0.00025)
    max_area = img_area * 0.025
    candidates: list[tuple[float, float, float]] = []

    for contour in contours:
        ok, (cx, cy), area = _is_square_contour(
            contour,
            min_area,
            max_area,
            min_extent=0.78,
            require_quad_vertices=True,
        )
        if not ok:
            continue
        # Only accept markers outside the central bubble grid zone
        in_x_margin = cx < w * 0.28 or cx > w * 0.72
        in_y_margin = cy < h * 0.25 or cy > h * 0.75
        if in_x_margin and in_y_margin:
            candidates.append((cx, cy, area))

    return candidates


def _select_four_corner_markers(
    candidates: list[tuple[float, float, float]], img_shape: tuple[int, int]
) -> np.ndarray | None:
    """Pick the best 4 markers corresponding to TL, TR, BR, BL corners."""
    if len(candidates) < 4:
        return None

    h, w = img_shape
    ideal_corners = np.array(
        [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
        dtype=np.float32,
    )

    selected: list[tuple[float, float]] = []
    used_indices: set[int] = set()

    for corner in ideal_corners:
        best_idx = -1
        best_dist = float("inf")
        for idx, (cx, cy, _score) in enumerate(candidates):
            if idx in used_indices:
                continue
            dist = float(np.hypot(cx - corner[0], cy - corner[1]))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx == -1:
            return None
        used_indices.add(best_idx)
        selected.append((candidates[best_idx][0], candidates[best_idx][1]))

    ordered = order_corner_points(np.array(selected, dtype=np.float32))
    if not _validate_marker_quad(ordered, img_shape):
        return None
    return ordered


def _validate_marker_quad(quad: np.ndarray, img_shape: tuple[int, int]) -> bool:
    """Verify the 4 ordered corner points form a valid portrait OMR frame."""
    h, w = img_shape
    img_area = float(h * w)

    # Check convexity
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return False

    quad_area = float(cv2.contourArea(quad))
    if quad_area < img_area * 0.12:
        return False

    top_w = float(np.linalg.norm(quad[1] - quad[0]))
    bot_w = float(np.linalg.norm(quad[2] - quad[3]))
    left_h = float(np.linalg.norm(quad[3] - quad[0]))
    right_h = float(np.linalg.norm(quad[2] - quad[1]))

    avg_w = (top_w + bot_w) / 2.0
    avg_h = (left_h + right_h) / 2.0
    if avg_w < 50.0 or avg_h < 50.0:
        return False

    # Opposite sides should be reasonably balanced (reject severely degenerate quads)
    if min(top_w, bot_w) / max(top_w, bot_w) < 0.55:
        return False
    if min(left_h, right_h) / max(left_h, right_h) < 0.55:
        return False

    # Expected A4 marker frame aspect ratio is ~0.665 (width < height)
    aspect = avg_w / avg_h
    if not (0.42 <= aspect <= 0.98):
        return False

    return True


def find_alignment_markers(gray: np.ndarray) -> np.ndarray:
    """Locate and return the 4 ordered alignment marker centers [TL, TR, BR, BL].

    Raises:
        OMRProcessingError: If 4 valid alignment markers cannot be detected reliably.
    """
    h, w = gray.shape[:2]
    img_area = float(h * w)
    blurred = cv2.GaussianBlur(gray, config.GAUSSIAN_BLUR_KERNEL, 0)

    # Try Otsu global threshold first, then large-block adaptive threshold for uneven light
    _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    large_block = max(51, (min(h, w) // 12) | 1)
    adapt_inv = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        large_block,
        12,
    )

    for binary_inv in (otsu_inv, adapt_inv):
        nested = _find_nested_markers(binary_inv, img_area)
        quad = _select_four_corner_markers(nested, (h, w))
        if quad is not None:
            return quad

    # Fallback: solid square markers in the 4 outer corners
    for binary_inv in (otsu_inv, adapt_inv):
        solid = _find_solid_square_markers(binary_inv, (h, w))
        quad = _select_four_corner_markers(solid, (h, w))
        if quad is not None:
            return quad

    raise OMRProcessingError(
        "Could not detect all 4 corner alignment markers on the sheet. "
        "Please ensure the full OMR sheet is visible, well-lit, upright, "
        "and none of the 4 corner square markers are covered or cropped."
    )


def warp_sheet(
    image: np.ndarray,
    markers: np.ndarray,
    width: int = config.WARP_WIDTH,
    height: int = config.WARP_HEIGHT,
) -> np.ndarray:
    """Correct rotation and perspective distortion using the 4 marker centers."""
    dst = np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(markers.astype(np.float32), dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR)


def threshold_warped_sheet(warped_gray: np.ndarray) -> np.ndarray:
    """Apply Gaussian blur + adaptive thresholding to isolate dark ink marks."""
    blurred = cv2.GaussianBlur(warped_gray, config.GAUSSIAN_BLUR_KERNEL, 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        config.ADAPTIVE_BLOCK_SIZE,
        config.ADAPTIVE_C,
    )


def compute_bubble_fill_ratio(
    binary_inv: np.ndarray,
    cx: int,
    cy: int,
    inner_radius: int,
) -> float:
    """Return the fraction (0.0-1.0) of foreground dark pixels inside a bubble."""
    h, w = binary_inv.shape[:2]
    r = max(2, inner_radius)

    x1 = max(0, cx - r)
    y1 = max(0, cy - r)
    x2 = min(w, cx + r + 1)
    y2 = min(h, cy + r + 1)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    roi = binary_inv[y1:y2, x1:x2]
    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.circle(mask, (cx - x1, cy - y1), r, 255, -1)

    total_pixels = int(np.count_nonzero(mask))
    if total_pixels == 0:
        return 0.0

    filled_pixels = int(np.count_nonzero(cv2.bitwise_and(roi, roi, mask=mask)))
    return round(filled_pixels / float(total_pixels), 4)


def extract_bubble_fill_ratios(
    binary_inv: np.ndarray,
    layout: SheetLayout,
) -> dict[int, dict[str, float]]:
    """Measure fill ratios for every question and option using template coordinates."""
    h, w = binary_inv.shape[:2]
    ratios: dict[int, dict[str, float]] = {
        q: {} for q in range(1, layout.num_questions + 1)
    }

    for bubble in layout.bubbles:
        cx = int(round(bubble.u * (w - 1)))
        cy = int(round(bubble.v * (h - 1)))
        outer_r = bubble.radius_u * w
        inner_r = max(2, int(round(outer_r * config.BUBBLE_INNER_RADIUS_RATIO)))
        ratios[bubble.question][bubble.option] = compute_bubble_fill_ratio(
            binary_inv, cx, cy, inner_r
        )

    return ratios


def classify_and_score_answers(
    fill_ratios: dict[int, dict[str, float]],
    answer_key: dict[str, str] | dict[int, str],
    num_questions: int = config.DEFAULT_NUM_QUESTIONS,
    options: tuple[str, ...] | list[str] = config.DEFAULT_OPTIONS,
    fill_threshold: float = config.BUBBLE_FILL_THRESHOLD,
) -> dict[str, Any]:
    """Identify marked/blank/multi-marked answers and score against ``answer_key``."""
    normalized_key = {str(k): str(v).upper() for k, v in answer_key.items()}

    question_results: list[dict[str, Any]] = []
    correct_count = 0
    incorrect_count = 0
    unanswered_count = 0
    multiple_marked_count = 0
    total_marks = 0

    for q_num in range(1, num_questions + 1):
        q_ratios = fill_ratios.get(q_num, {opt: 0.0 for opt in options})
        marked = [opt for opt in options if q_ratios.get(opt, 0.0) >= fill_threshold]
        expected = normalized_key.get(str(q_num), "")

        if len(marked) == 0:
            status = "unanswered"
            detected_display = "Unanswered"
            marks = config.MARKS_UNANSWERED
            flagged = False
            unanswered_count += 1
        elif len(marked) > 1:
            status = "multiple_marked"
            detected_display = ", ".join(marked)
            marks = config.MARKS_MULTIPLE
            flagged = True
            multiple_marked_count += 1
        else:
            selected = marked[0]
            detected_display = selected
            flagged = False
            if expected and selected == expected:
                status = "correct"
                marks = config.MARKS_CORRECT
                correct_count += 1
            else:
                status = "incorrect"
                marks = config.MARKS_INCORRECT
                incorrect_count += 1

        total_marks += marks
        question_results.append(
            {
                "question": q_num,
                "expected": expected or "-",
                "marked_options": marked,
                "detected_display": detected_display,
                "status": status,
                "marks": marks,
                "flagged_for_review": flagged,
                "fill_ratios": q_ratios,
            }
        )

    max_marks = num_questions * config.MARKS_CORRECT
    percentage = round((total_marks / max_marks) * 100, 2) if max_marks > 0 else 0.0

    return {
        "total_questions": num_questions,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "unanswered_count": unanswered_count,
        "multiple_marked_count": multiple_marked_count,
        "total_marks": total_marks,
        "max_marks": max_marks,
        "percentage": percentage,
        "fill_threshold": fill_threshold,
        "question_results": question_results,
    }


def evaluate_omr_sheet(
    image_path: str | Path,
    answer_key: dict[str, str] | dict[int, str],
    num_questions: int = config.DEFAULT_NUM_QUESTIONS,
    options: tuple[str, ...] | list[str] = config.DEFAULT_OPTIONS,
    fill_threshold: float = config.BUBBLE_FILL_THRESHOLD,
) -> dict[str, Any]:
    """Run the full OpenCV OMR evaluation pipeline on an image file."""
    image = load_image(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    markers = find_alignment_markers(gray)
    warped_gray = warp_sheet(gray, markers, config.WARP_WIDTH, config.WARP_HEIGHT)
    binary_inv = threshold_warped_sheet(warped_gray)

    layout = compute_sheet_layout(num_questions=num_questions, options=options)
    fill_ratios = extract_bubble_fill_ratios(binary_inv, layout)

    evaluation = classify_and_score_answers(
        fill_ratios=fill_ratios,
        answer_key=answer_key,
        num_questions=num_questions,
        options=options,
        fill_threshold=fill_threshold,
    )
    evaluation["detected_markers"] = markers.round(2).tolist()
    return evaluation
