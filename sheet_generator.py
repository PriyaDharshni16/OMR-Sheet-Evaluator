"""Printable A4 OMR sheet layout and ReportLab PDF generator.

This module acts as the single source of truth for the OMR sheet geometry.
Both the ReportLab PDF generator and the OpenCV evaluator derive bubble and
alignment-marker coordinates from ``compute_sheet_layout()``, ensuring exact
geometric alignment without hardcoded magic numbers scattered across files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

import config

# A4 dimensions in points (1 pt = 1/72 inch): 595.2756 x 841.8898
PAGE_WIDTH_PT, PAGE_HEIGHT_PT = A4

# Corner alignment marker geometry in points (center coordinates on A4 page)
MARKER_MARGIN_X_PT = 49.0
MARKER_MARGIN_TOP_PT = 46.89
MARKER_MARGIN_BOTTOM_PT = 47.0
MARKER_OUTER_SIZE_PT = 26.0
MARKER_MID_SIZE_PT = 16.0
MARKER_INNER_SIZE_PT = 8.0

FRAME_LEFT_PT = MARKER_MARGIN_X_PT
FRAME_RIGHT_PT = PAGE_WIDTH_PT - MARKER_MARGIN_X_PT
FRAME_TOP_PT = PAGE_HEIGHT_PT - MARKER_MARGIN_TOP_PT
FRAME_BOTTOM_PT = MARKER_MARGIN_BOTTOM_PT

FRAME_WIDTH_PT = FRAME_RIGHT_PT - FRAME_LEFT_PT    # ~497.28 pt
FRAME_HEIGHT_PT = FRAME_TOP_PT - FRAME_BOTTOM_PT   # ~748.00 pt


@dataclass(frozen=True)
class BubbleSpec:
    """Normalized location and radius of one answer bubble inside marker frame."""

    question: int
    option: str
    u: float          # Normalized X in [0, 1] from left marker center to right
    v: float          # Normalized Y in [0, 1] from top marker center to bottom
    radius_u: float   # Radius normalized by FRAME_WIDTH_PT


@dataclass(frozen=True)
class SheetLayout:
    """Complete OMR sheet geometry shared by PDF generation and OpenCV detection."""

    num_questions: int
    options: tuple[str, ...]
    num_columns: int
    rows_per_col: int
    bubble_radius_pt: float
    bubbles: tuple[BubbleSpec, ...]


def compute_sheet_layout(
    num_questions: int = config.DEFAULT_NUM_QUESTIONS,
    options: tuple[str, ...] | list[str] = config.DEFAULT_OPTIONS,
) -> SheetLayout:
    """Compute normalized coordinates for all answer bubbles on an A4 sheet.

    Supports any reasonable question count (5-60) and option list (e.g. A-D or A-E).
    Coordinates (u, v) are expressed relative to the 4 corner alignment markers:
      (0, 0) = Top-Left marker center
      (1, 0) = Top-Right marker center
      (1, 1) = Bottom-Right marker center
      (0, 1) = Bottom-Left marker center
    """
    if not (config.MIN_QUESTIONS <= num_questions <= config.MAX_QUESTIONS):
        raise ValueError(
            f"num_questions must be between {config.MIN_QUESTIONS} and {config.MAX_QUESTIONS}."
        )
    options_tuple = tuple(options)
    if len(options_tuple) < 2:
        raise ValueError("At least 2 options are required.")

    # Choose column count cleanly based on question count
    if num_questions <= 10:
        num_columns = 1
    elif num_questions <= 40:
        num_columns = 2
    else:
        num_columns = 3

    rows_per_col = math.ceil(num_questions / num_columns)

    # Reserve top portion of the marker frame for title, student info, and instructions
    grid_top_v = 0.285
    grid_bottom_v = 0.945
    grid_left_u = 0.065
    grid_right_u = 0.935

    col_gap_u = 0.055 if num_columns > 1 else 0.0
    total_gap_u = col_gap_u * (num_columns - 1)
    col_width_u = (grid_right_u - grid_left_u - total_gap_u) / num_columns

    # Row spacing and bubble size
    available_v = grid_bottom_v - grid_top_v
    # First sub-row inside grid is the column header (Q# | A B C D)
    row_step_v = available_v / (rows_per_col + 0.9)

    # Scale bubble radius gracefully for higher question counts
    max_radius_pt = 9.0 if rows_per_col <= 15 else 7.2
    row_height_pt = row_step_v * FRAME_HEIGHT_PT
    bubble_radius_pt = min(max_radius_pt, row_height_pt * 0.27)

    # Limit bubble radius horizontally if there are many columns/options
    opt_area_u = col_width_u * 0.72
    opt_step_u = opt_area_u / len(options_tuple)
    bubble_radius_pt = min(bubble_radius_pt, (opt_step_u * FRAME_WIDTH_PT) * 0.34)
    radius_u = bubble_radius_pt / FRAME_WIDTH_PT

    bubbles: list[BubbleSpec] = []
    for q_idx in range(num_questions):
        q_num = q_idx + 1
        col_idx = q_idx // rows_per_col
        row_idx = q_idx % rows_per_col

        col_start_u = grid_left_u + col_idx * (col_width_u + col_gap_u)
        first_opt_u = col_start_u + col_width_u * 0.28 + opt_step_u * 0.5
        row_v = grid_top_v + (row_idx + 1.0) * row_step_v

        for opt_idx, opt_label in enumerate(options_tuple):
            opt_u = first_opt_u + opt_idx * opt_step_u
            bubbles.append(
                BubbleSpec(
                    question=q_num,
                    option=opt_label,
                    u=opt_u,
                    v=row_v,
                    radius_u=radius_u,
                )
            )

    return SheetLayout(
        num_questions=num_questions,
        options=options_tuple,
        num_columns=num_columns,
        rows_per_col=rows_per_col,
        bubble_radius_pt=bubble_radius_pt,
        bubbles=tuple(bubbles),
    )


def _uv_to_pdf_pt(u: float, v: float) -> tuple[float, float]:
    """Convert normalized marker-frame (u, v) to ReportLab A4 points (origin bottom-left)."""
    x = FRAME_LEFT_PT + u * FRAME_WIDTH_PT
    y = FRAME_TOP_PT - v * FRAME_HEIGHT_PT
    return x, y


def _draw_alignment_marker(c: canvas.Canvas, cx: float, cy: float) -> None:
    """Draw a high-contrast concentric square fiducial marker centered at (cx, cy)."""
    # Outer black square
    s_outer = MARKER_OUTER_SIZE_PT
    c.setFillColor(colors.black)
    c.rect(cx - s_outer / 2, cy - s_outer / 2, s_outer, s_outer, stroke=0, fill=1)

    # Middle white square
    s_mid = MARKER_MID_SIZE_PT
    c.setFillColor(colors.white)
    c.rect(cx - s_mid / 2, cy - s_mid / 2, s_mid, s_mid, stroke=0, fill=1)

    # Inner black square
    s_inner = MARKER_INNER_SIZE_PT
    c.setFillColor(colors.black)
    c.rect(cx - s_inner / 2, cy - s_inner / 2, s_inner, s_inner, stroke=0, fill=1)


def generate_omr_pdf(
    output_path: str | Path,
    num_questions: int = config.DEFAULT_NUM_QUESTIONS,
    options: tuple[str, ...] | list[str] = config.DEFAULT_OPTIONS,
    title: str = "OMR ANSWER SHEET",
    subtitle: str = "AI-Powered OMR Sheet Evaluation System",
) -> Path:
    """Generate a printable A4 OMR sheet PDF at ``output_path``."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    layout = compute_sheet_layout(num_questions=num_questions, options=options)
    c = canvas.Canvas(str(out_path), pagesize=A4)
    c.setTitle(title)

    # White background
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_WIDTH_PT, PAGE_HEIGHT_PT, stroke=0, fill=1)

    # 1. Draw the 4 corner alignment markers
    marker_centers = (
        (FRAME_LEFT_PT, FRAME_TOP_PT),       # Top-Left
        (FRAME_RIGHT_PT, FRAME_TOP_PT),      # Top-Right
        (FRAME_RIGHT_PT, FRAME_BOTTOM_PT),   # Bottom-Right
        (FRAME_LEFT_PT, FRAME_BOTTOM_PT),    # Bottom-Left
    )
    for mx, my in marker_centers:
        _draw_alignment_marker(c, mx, my)

    # 2. Header band
    navy = colors.HexColor("#1E293B")
    slate = colors.HexColor("#475569")
    border_gray = colors.HexColor("#CBD5E1")
    light_bg = colors.HexColor("#F8FAFC")

    header_x, header_y = _uv_to_pdf_pt(0.5, 0.032)
    c.setFillColor(navy)
    c.setFont("Helvetica-Bold", 17)
    c.drawCentredString(header_x, header_y, title)

    sub_x, sub_y = _uv_to_pdf_pt(0.5, 0.056)
    c.setFillColor(slate)
    c.setFont("Helvetica", 9.5)
    c.drawCentredString(
        sub_x,
        sub_y,
        f"{subtitle}  |  {layout.num_questions} Questions ({'/'.join(layout.options)})",
    )

    # Divider line
    line_x1, line_y = _uv_to_pdf_pt(0.065, 0.072)
    line_x2, _ = _uv_to_pdf_pt(0.935, 0.072)
    c.setStrokeColor(navy)
    c.setLineWidth(1.2)
    c.line(line_x1, line_y, line_x2, line_y)

    # 3. Student details box
    box_x1, box_y_top = _uv_to_pdf_pt(0.065, 0.088)
    box_x2, box_y_bot = _uv_to_pdf_pt(0.935, 0.168)
    c.setFillColor(light_bg)
    c.setStrokeColor(border_gray)
    c.setLineWidth(0.9)
    c.roundRect(box_x1, box_y_bot, box_x2 - box_x1, box_y_top - box_y_bot, 4, stroke=1, fill=1)

    c.setFillColor(navy)
    c.setFont("Helvetica-Bold", 10)
    name_label_x, name_label_y = _uv_to_pdf_pt(0.085, 0.116)
    c.drawString(name_label_x, name_label_y, "Student Name:")
    reg_label_x, reg_label_y = _uv_to_pdf_pt(0.085, 0.149)
    c.drawString(reg_label_x, reg_label_y, "Registration No.:")

    # Fill lines for Student Name and Registration No.
    c.setStrokeColor(slate)
    c.setLineWidth(0.75)
    name_line_x1, _ = _uv_to_pdf_pt(0.255, 0.118)
    name_line_x2, _ = _uv_to_pdf_pt(0.910, 0.118)
    c.line(name_line_x1, name_label_y - 2, name_line_x2, name_label_y - 2)

    reg_line_x1, _ = _uv_to_pdf_pt(0.275, 0.151)
    reg_line_x2, _ = _uv_to_pdf_pt(0.640, 0.151)
    c.line(reg_line_x1, reg_label_y - 2, reg_line_x2, reg_label_y - 2)

    date_label_x, _ = _uv_to_pdf_pt(0.665, 0.149)
    c.drawString(date_label_x, reg_label_y, "Date:")
    date_line_x1, _ = _uv_to_pdf_pt(0.730, 0.151)
    date_line_x2, _ = _uv_to_pdf_pt(0.910, 0.151)
    c.line(date_line_x1, reg_label_y - 2, date_line_x2, reg_label_y - 2)

    # 4. Instructions box
    inst_x1, inst_y_top = _uv_to_pdf_pt(0.065, 0.180)
    inst_x2, inst_y_bot = _uv_to_pdf_pt(0.935, 0.258)
    c.setFillColor(colors.white)
    c.setStrokeColor(border_gray)
    c.setLineWidth(0.8)
    c.roundRect(inst_x1, inst_y_bot, inst_x2 - inst_x1, inst_y_top - inst_y_bot, 4, stroke=1, fill=1)

    c.setFillColor(navy)
    c.setFont("Helvetica-Bold", 8.8)
    inst_title_x, inst_title_y = _uv_to_pdf_pt(0.085, 0.197)
    c.drawString(inst_title_x, inst_title_y, "INSTRUCTIONS FOR FILLING THE OMR SHEET:")

    c.setFillColor(slate)
    c.setFont("Helvetica", 8.2)
    lines = [
        "1. Use a dark black or dark blue ballpoint pen (or HB pencil) to fill the circles completely.",
        "2. Mark only ONE option per question. Multiple marks on the same question receive 0 marks.",
        "3. Do not fold, crease, smudge, or write over the four corner alignment square markers.",
    ]
    for idx, line in enumerate(lines):
        lx, ly = _uv_to_pdf_pt(0.085, 0.215 + idx * 0.0155)
        c.drawString(lx, ly, line)

    # 5. Column headers & answer bubbles
    # Group bubbles by question to draw question numbers cleanly once per row
    bubbles_by_q: dict[int, list[BubbleSpec]] = {}
    for b in layout.bubbles:
        bubbles_by_q.setdefault(b.question, []).append(b)

    # Draw subtle panel border behind each column
    grid_top_v = 0.272
    grid_bottom_v = 0.952
    col_gap_u = 0.055 if layout.num_columns > 1 else 0.0
    col_width_u = (0.935 - 0.065 - col_gap_u * (layout.num_columns - 1)) / layout.num_columns

    for col_idx in range(layout.num_columns):
        c_u1 = 0.065 + col_idx * (col_width_u + col_gap_u)
        c_u2 = c_u1 + col_width_u
        px1, py_top = _uv_to_pdf_pt(c_u1, grid_top_v)
        px2, py_bot = _uv_to_pdf_pt(c_u2, grid_bottom_v)

        c.setFillColor(colors.white)
        c.setStrokeColor(border_gray)
        c.setLineWidth(0.8)
        c.roundRect(px1, py_bot, px2 - px1, py_top - py_bot, 4, stroke=1, fill=1)

        # Header text (Q# and option letters)
        first_q = col_idx * layout.rows_per_col + 1
        if first_q <= layout.num_questions:
            hdr_v = 0.296
            q_hdr_x, q_hdr_y = _uv_to_pdf_pt(c_u1 + col_width_u * 0.11, hdr_v)
            c.setFillColor(navy)
            c.setFont("Helvetica-Bold", 9)
            c.drawCentredString(q_hdr_x, q_hdr_y, "Q#")

            for b in bubbles_by_q[first_q]:
                ox, _ = _uv_to_pdf_pt(b.u, hdr_v)
                c.drawCentredString(ox, q_hdr_y, b.option)

    # Draw question numbers and circular bubbles
    r_pt = layout.bubble_radius_pt
    for q_num, q_bubbles in bubbles_by_q.items():
        col_idx = (q_num - 1) // layout.rows_per_col
        c_u1 = 0.065 + col_idx * (col_width_u + col_gap_u)
        q_u = c_u1 + col_width_u * 0.11
        q_v = q_bubbles[0].v

        qx, qy = _uv_to_pdf_pt(q_u, q_v)
        c.setFillColor(navy)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawCentredString(qx, qy - 3.3, f"{q_num:02d}")

        for b in q_bubbles:
            bx, by = _uv_to_pdf_pt(b.u, b.v)
            c.setStrokeColor(colors.HexColor("#334155"))
            c.setFillColor(colors.white)
            c.setLineWidth(1.1)
            c.circle(bx, by, r_pt, stroke=1, fill=1)

            # Very faint centered option letter inside empty bubble (helpful for students,
            # light enough that inner-circle adaptive fill stays near 0.00)
            c.setFillColor(colors.HexColor("#CBD5E1"))
            c.setFont("Helvetica", 6.5)
            c.drawCentredString(bx, by - 2.2, b.option)

    # Footer note inside bottom marker corridor
    foot_x, foot_y = _uv_to_pdf_pt(0.5, 0.985)
    c.setFillColor(slate)
    c.setFont("Helvetica", 7.5)
    c.drawCentredString(foot_x, foot_y, "Generated by AI-Powered OMR Sheet Evaluation System")

    c.showPage()
    c.save()
    return out_path


def render_synthetic_omr_image(
    answers: dict[int | str, str | list[str]] | None = None,
    num_questions: int = config.DEFAULT_NUM_QUESTIONS,
    options: tuple[str, ...] | list[str] = config.DEFAULT_OPTIONS,
    page_width_px: int = 1240,
    page_height_px: int = 1754,
    fill_style: str = "solid",
):
    """Render an A4-proportioned OMR sheet image using OpenCV for samples & tests.

    Args:
        answers: Mapping of question number -> option letter (e.g. ``{1: "A"}``),
            list of option letters for multiple-marked (e.g. ``{2: ["A", "C"]}``),
            or ``None`` / ``""`` for blank.
        num_questions: Number of questions on the sheet.
        options: Selectable option labels.
        page_width_px: Output image width in pixels.
        page_height_px: Output image height in pixels.
        fill_style: ``"solid"`` (dark pen mark) or ``"light"`` (pencil mark).

    Returns:
        BGR NumPy image matching the PDF template geometry.
    """
    import cv2
    import numpy as np

    img = np.full((page_height_px, page_width_px, 3), 255, dtype=np.uint8)
    sx = page_width_px / PAGE_WIDTH_PT
    sy = page_height_px / PAGE_HEIGHT_PT

    def pt_to_px(x_pt: float, y_pt_from_bottom: float) -> tuple[int, int]:
        px = int(round(x_pt * sx))
        py = int(round((PAGE_HEIGHT_PT - y_pt_from_bottom) * sy))
        return px, py

    # 1. Draw the 4 corner alignment markers
    marker_centers = (
        (FRAME_LEFT_PT, FRAME_TOP_PT),
        (FRAME_RIGHT_PT, FRAME_TOP_PT),
        (FRAME_RIGHT_PT, FRAME_BOTTOM_PT),
        (FRAME_LEFT_PT, FRAME_BOTTOM_PT),
    )
    for mx_pt, my_pt in marker_centers:
        cx, cy = pt_to_px(mx_pt, my_pt)
        for size_pt, color in (
            (MARKER_OUTER_SIZE_PT, (0, 0, 0)),
            (MARKER_MID_SIZE_PT, (255, 255, 255)),
            (MARKER_INNER_SIZE_PT, (0, 0, 0)),
        ):
            half_w = int(round((size_pt * sx) / 2.0))
            half_h = int(round((size_pt * sy) / 2.0))
            cv2.rectangle(img, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), color, -1)

    # 2. Header text & student fields (visual parity with PDF)
    hx, hy = pt_to_px(*_uv_to_pdf_pt(0.5, 0.036))
    cv2.putText(
        img,
        "OMR ANSWER SHEET",
        (hx - 185, hy),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (30, 41, 59),
        2,
        cv2.LINE_AA,
    )
    nx, ny = pt_to_px(*_uv_to_pdf_pt(0.085, 0.118))
    cv2.putText(
        img,
        "Student Name: Sample Student",
        (nx, ny),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (71, 85, 105),
        1,
        cv2.LINE_AA,
    )
    rx, ry = pt_to_px(*_uv_to_pdf_pt(0.085, 0.150))
    cv2.putText(
        img,
        "Registration No.: REG-2026-001",
        (rx, ry),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (71, 85, 105),
        1,
        cv2.LINE_AA,
    )

    # 3. Draw question numbers, bubbles, and filled marks
    layout = compute_sheet_layout(num_questions=num_questions, options=options)
    normalized_answers: dict[int, set[str]] = {}
    if answers:
        for q_key, val in answers.items():
            q_int = int(q_key)
            if isinstance(val, (list, tuple, set)):
                normalized_answers[q_int] = {str(v).upper() for v in val if v}
            elif val:
                normalized_answers[q_int] = {str(val).upper()}

    r_px = max(6, int(round(layout.bubble_radius_pt * sx)))
    ink_color = (25, 25, 30) if fill_style == "solid" else (85, 85, 95)

    col_gap_u = 0.055 if layout.num_columns > 1 else 0.0
    col_width_u = (0.935 - 0.065 - col_gap_u * (layout.num_columns - 1)) / layout.num_columns

    drawn_questions: set[int] = set()
    for b in layout.bubbles:
        if b.question not in drawn_questions:
            drawn_questions.add(b.question)
            col_idx = (b.question - 1) // layout.rows_per_col
            c_u1 = 0.065 + col_idx * (col_width_u + col_gap_u)
            qx, qy = pt_to_px(*_uv_to_pdf_pt(c_u1 + col_width_u * 0.11, b.v))
            cv2.putText(
                img,
                f"{b.question:02d}",
                (qx - 16, qy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (30, 41, 59),
                2,
                cv2.LINE_AA,
            )

        bx, by = pt_to_px(*_uv_to_pdf_pt(b.u, b.v))
        is_marked = b.option in normalized_answers.get(b.question, set())
        if is_marked:
            cv2.circle(img, (bx, by), max(4, int(round(r_px * 0.92))), ink_color, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (bx, by), r_px, (51, 65, 85), 2, cv2.LINE_AA)
            cv2.putText(
                img,
                b.option,
                (bx - 5, by + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (203, 213, 225),
                1,
                cv2.LINE_AA,
            )

    return img

