"""Configuration settings for the AI-Powered OMR Sheet Evaluation System."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

# Base project directory
BASE_DIR = Path(__file__).resolve().parent

# Storage directories
UPLOAD_FOLDER = BASE_DIR / "uploads"
GENERATED_FOLDER = BASE_DIR / "generated"
DATA_FOLDER = BASE_DIR / "data"
SAMPLE_FOLDER = BASE_DIR / "sample"

# Persistent data files (stored locally as JSON, no external DB or secrets needed)
ANSWER_KEY_FILE = DATA_FOLDER / "answer_key.json"
EVALUATIONS_FILE = DATA_FOLDER / "evaluations.json"

# Flask security & upload settings
# Generated dynamically per process if FLASK_SECRET_KEY env var is not set.
SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit
ALLOWED_EXTENSIONS = frozenset({"png", "jpg", "jpeg"})
ALLOWED_MIME_TYPES = frozenset({"image/png", "image/jpeg"})
MAX_STORED_EVALUATIONS = 50

# Configurable OMR sheet structure
DEFAULT_NUM_QUESTIONS = 20
DEFAULT_OPTIONS: tuple[str, ...] = ("A", "B", "C", "D")
MIN_QUESTIONS = 5
MAX_QUESTIONS = 60

# Marking scheme (default: +1 correct, 0 incorrect, 0 blank, 0 multiple-marked)
MARKS_CORRECT = 1
MARKS_INCORRECT = 0
MARKS_UNANSWERED = 0
MARKS_MULTIPLE = 0

# Canonical warped frame dimensions (pixels) between the 4 alignment marker centers.
# Aspect ratio matches the A4 marker rectangle (497.28 pt x 748.0 pt ~= 1 : 1.5042).
WARP_WIDTH = 1000
WARP_HEIGHT = 1504

# OpenCV preprocessing & bubble detection thresholds
# ---------------------------------------------------------------------------
# GAUSSIAN_BLUR_KERNEL: Smoothing kernel size applied before thresholding to
#   suppress paper grain and camera sensor noise.
GAUSSIAN_BLUR_KERNEL = (5, 5)

# ADAPTIVE_BLOCK_SIZE & ADAPTIVE_C: Parameters for adaptive Gaussian
#   thresholding used to separate dark ink/marks from uneven paper lighting.
#   Block size (odd integer >= 3) is wider than the ~24px inner bubble diameter
#   so solidly filled bubbles are not hollowed out in the center.
ADAPTIVE_BLOCK_SIZE = 55
ADAPTIVE_C = 22

# BUBBLE_INNER_RADIUS_RATIO: Fraction of the printed bubble radius sampled when
#   measuring fill ratio. Using 0.72 ignores the printed circle outline so an
#   empty bubble stays near 0.00 fill ratio.
BUBBLE_INNER_RADIUS_RATIO = 0.72

# BUBBLE_FILL_THRESHOLD: Minimum filled-pixel ratio (0.0 to 1.0) inside the
#   inner bubble region to classify a bubble as MARKED.
#   - Typical empty bubble: 0.00 - 0.10
#   - Typical stray pen dot / light smudge: 0.10 - 0.25
#   - Typical properly filled bubble: 0.55 - 0.98
#   If 0 bubbles >= threshold -> Unanswered.
#   If 1 bubble  >= threshold -> Selected answer.
#   If 2+ bubbles >= threshold -> Multiple-marked (flagged for review).
BUBBLE_FILL_THRESHOLD = 0.45

# MARKER_ASPECT_TOLERANCE: Allowed width/height ratio deviation from 1.0 when
#   identifying square corner alignment markers.
MARKER_MIN_ASPECT = 0.65
MARKER_MAX_ASPECT = 1.45
