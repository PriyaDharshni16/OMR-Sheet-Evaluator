"""Flask web application for the AI-Powered OMR Sheet Evaluation System."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

import config
from omr import OMRProcessingError, evaluate_omr_sheet
from sheet_generator import generate_omr_pdf


def _ensure_directories(app: Flask) -> None:
    """Create required runtime directories if they do not exist."""
    for folder in (
        Path(app.config["UPLOAD_FOLDER"]),
        Path(app.config["GENERATED_FOLDER"]),
        Path(app.config["DATA_FOLDER"]),
    ):
        folder.mkdir(parents=True, exist_ok=True)


def _is_valid_image_magic(stream: Any, ext: str) -> bool:
    """Verify file header magic bytes match JPG/JPEG or PNG."""
    pos = stream.tell()
    try:
        header = stream.read(12)
    finally:
        stream.seek(pos)

    if ext == "png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in {"jpg", "jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    return False


def validate_uploaded_image(file_storage: Any) -> tuple[bool, str, str]:
    """Validate uploaded image extension, MIME type, and file signature.

    Returns:
        (is_valid, extension, error_message)
    """
    if file_storage is None or not file_storage.filename:
        return False, "", "Please choose an OMR sheet image to upload."

    safe_name = secure_filename(file_storage.filename)
    if "." not in safe_name:
        return False, "", "Invalid filename. Supported formats are JPG, JPEG, and PNG."

    ext = safe_name.rsplit(".", 1)[1].lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        return (
            False,
            "",
            f"Unsupported file format '.{ext}'. Please upload a JPG, JPEG, or PNG image.",
        )

    mimetype = (file_storage.mimetype or "").lower()
    if mimetype and mimetype not in config.ALLOWED_MIME_TYPES:
        return (
            False,
            "",
            f"Unsupported MIME type '{mimetype}'. Only PNG and JPEG images are allowed.",
        )

    if not _is_valid_image_magic(file_storage.stream, ext):
        return (
            False,
            "",
            "The uploaded file content does not match a valid JPG or PNG image.",
        )

    return True, ext, ""


def load_answer_key(answer_key_file: Path | None = None) -> dict[str, Any]:
    """Load the active answer key from disk, returning defaults if none exists."""
    path = answer_key_file or config.ANSWER_KEY_FILE
    default_payload: dict[str, Any] = {
        "num_questions": config.DEFAULT_NUM_QUESTIONS,
        "options": list(config.DEFAULT_OPTIONS),
        "answers": {},
        "updated_at": None,
    }
    if not path.exists():
        return default_payload

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_payload
        num_questions = int(data.get("num_questions", config.DEFAULT_NUM_QUESTIONS))
        options = list(data.get("options", config.DEFAULT_OPTIONS))
        raw_answers = data.get("answers", {})
        answers = (
            {str(k): str(v).upper() for k, v in raw_answers.items()}
            if isinstance(raw_answers, dict)
            else {}
        )
        return {
            "num_questions": num_questions,
            "options": options,
            "answers": answers,
            "updated_at": data.get("updated_at"),
        }
    except (OSError, ValueError, TypeError):
        return default_payload


_STORAGE_LOCK = threading.Lock()


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.stem}_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def save_answer_key(
    answers: dict[str, str],
    num_questions: int = config.DEFAULT_NUM_QUESTIONS,
    options: list[str] | tuple[str, ...] = config.DEFAULT_OPTIONS,
    answer_key_file: Path | None = None,
) -> dict[str, Any]:
    """Persist the active answer key to JSON storage."""
    path = answer_key_file or config.ANSWER_KEY_FILE
    payload = {
        "num_questions": num_questions,
        "options": list(options),
        "answers": {str(k): str(v).upper() for k, v in answers.items()},
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with _STORAGE_LOCK:
        _atomic_write_json(path, payload)
    return payload


def load_evaluations(evaluations_file: Path | None = None) -> list[dict[str, Any]]:
    """Load saved evaluation records ordered most-recent first."""
    path = evaluations_file or config.EVALUATIONS_FILE
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_evaluation_record(
    record: dict[str, Any], evaluations_file: Path | None = None
) -> None:
    """Prepend a new evaluation record and persist history cleanly."""
    path = evaluations_file or config.EVALUATIONS_FILE
    with _STORAGE_LOCK:
        records = load_evaluations(path)
        records.insert(0, record)
        records = records[: config.MAX_STORED_EVALUATIONS]
        _atomic_write_json(path, records)


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=config.SECRET_KEY,
        MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
        UPLOAD_FOLDER=str(config.UPLOAD_FOLDER),
        GENERATED_FOLDER=str(config.GENERATED_FOLDER),
        DATA_FOLDER=str(config.DATA_FOLDER),
        ANSWER_KEY_FILE=str(config.ANSWER_KEY_FILE),
        EVALUATIONS_FILE=str(config.EVALUATIONS_FILE),
        NUM_QUESTIONS=config.DEFAULT_NUM_QUESTIONS,
        OPTIONS=list(config.DEFAULT_OPTIONS),
        FILL_THRESHOLD=config.BUBBLE_FILL_THRESHOLD,
    )
    if test_config:
        app.config.update(test_config)

    _ensure_directories(app)

    def _key_path() -> Path:
        return Path(app.config["ANSWER_KEY_FILE"])

    def _eval_path() -> Path:
        return Path(app.config["EVALUATIONS_FILE"])

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_error: RequestEntityTooLarge):
        max_mb = round(app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024), 1)
        flash(f"Uploaded file is too large. Maximum allowed size is {max_mb} MB.", "error")
        return redirect(url_for("upload"))

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "app_name": "AI-Powered OMR Sheet Evaluation System",
            "default_num_questions": app.config["NUM_QUESTIONS"],
        }

    @app.route("/")
    def index():
        """Dashboard showing summary metrics, recent evaluations, and quick actions."""
        evaluations = load_evaluations(_eval_path())
        key_data = load_answer_key(_key_path())
        key_configured = len(key_data["answers"]) == key_data["num_questions"]

        avg_percentage = 0.0
        if evaluations:
            avg_percentage = round(
                sum(float(item.get("percentage", 0.0)) for item in evaluations)
                / len(evaluations),
                1,
            )

        return render_template(
            "index.html",
            active_page="dashboard",
            total_evaluated=len(evaluations),
            recent_evaluations=evaluations[:6],
            avg_percentage=avg_percentage,
            key_configured=key_configured,
            key_data=key_data,
        )

    @app.route("/answer-key", methods=["GET", "POST"])
    def answer_key():
        """Create, view, and update the active answer key."""
        key_data = load_answer_key(_key_path())
        num_questions = int(app.config["NUM_QUESTIONS"])
        options = list(app.config["OPTIONS"])

        if request.method == "POST":
            action = request.form.get("action", "save")

            if action == "load_sample":
                sample_file = config.SAMPLE_FOLDER / "sample_answer_key.json"
                if sample_file.exists():
                    sample_payload = json.loads(sample_file.read_text(encoding="utf-8"))
                    raw_sample = sample_payload.get("answers", {})
                    sample_answers = {
                        str(q): str(raw_sample[str(q)]).upper()
                        for q in range(1, num_questions + 1)
                        if str(q) in raw_sample and str(raw_sample[str(q)]).upper() in options
                    }
                    if len(sample_answers) != num_questions:
                        flash(
                            f"Sample answer key does not cover all {num_questions} configured questions.",
                            "error",
                        )
                        return redirect(url_for("answer_key"))
                    save_answer_key(
                        sample_answers,
                        num_questions=num_questions,
                        options=options,
                        answer_key_file=_key_path(),
                    )
                    flash(f"Sample {num_questions}-question answer key loaded and saved.", "success")
                    return redirect(url_for("answer_key"))
                flash("Sample answer key file not found.", "error")
                return redirect(url_for("answer_key"))

            submitted_answers: dict[str, str] = {}
            missing_questions: list[int] = []
            for q in range(1, num_questions + 1):
                val = request.form.get(f"q_{q}", "").strip().upper()
                if val in options:
                    submitted_answers[str(q)] = val
                else:
                    missing_questions.append(q)

            if missing_questions:
                preview = ", ".join(str(q) for q in missing_questions[:5])
                suffix = "..." if len(missing_questions) > 5 else ""
                flash(
                    f"Please select an option for all {num_questions} questions "
                    f"(missing Q{preview}{suffix}).",
                    "error",
                )
                return render_template(
                    "answer_key.html",
                    active_page="answer_key",
                    num_questions=num_questions,
                    options=options,
                    answers=submitted_answers,
                    updated_at=key_data.get("updated_at"),
                ), 400

            save_answer_key(
                submitted_answers,
                num_questions=num_questions,
                options=options,
                answer_key_file=_key_path(),
            )
            flash("Answer key saved successfully and is now active for evaluation.", "success")
            return redirect(url_for("answer_key"))

        return render_template(
            "answer_key.html",
            active_page="answer_key",
            num_questions=num_questions,
            options=options,
            answers=key_data.get("answers", {}),
            updated_at=key_data.get("updated_at"),
        )

    @app.route("/upload", methods=["GET", "POST"])
    def upload():
        """Upload a scanned OMR sheet image and evaluate it against the active key."""
        key_data = load_answer_key(_key_path())
        key_configured = (
            len(key_data["answers"]) == key_data["num_questions"]
            and key_data["num_questions"] > 0
        )

        if request.method == "POST":
            if not key_configured:
                flash(
                    "No complete answer key is saved yet. Please configure and save "
                    "the Answer Key before evaluating OMR sheets.",
                    "error",
                )
                return redirect(url_for("answer_key"))

            uploaded_file = request.files.get("omr_image")
            is_valid, ext, error_msg = validate_uploaded_image(uploaded_file)
            if not is_valid:
                flash(error_msg, "error")
                return render_template(
                    "upload.html",
                    active_page="upload",
                    key_configured=key_configured,
                    key_data=key_data,
                ), 400

            student_name = (request.form.get("student_name") or "").strip()[:100]
            reg_number = (request.form.get("reg_number") or "").strip()[:50]

            temp_filename = f"{uuid.uuid4().hex}.{ext}"
            temp_path = Path(app.config["UPLOAD_FOLDER"]) / temp_filename

            try:
                uploaded_file.save(str(temp_path))
                result = evaluate_omr_sheet(
                    image_path=temp_path,
                    answer_key=key_data["answers"],
                    num_questions=key_data["num_questions"],
                    options=key_data["options"],
                    fill_threshold=float(app.config["FILL_THRESHOLD"]),
                )
            except OMRProcessingError as exc:
                flash(str(exc), "error")
                return render_template(
                    "upload.html",
                    active_page="upload",
                    key_configured=key_configured,
                    key_data=key_data,
                    student_name=student_name,
                    reg_number=reg_number,
                ), 422
            except Exception:
                flash(
                    "An unexpected error occurred while processing the OMR sheet. "
                    "Please verify the image file and try again.",
                    "error",
                )
                return render_template(
                    "upload.html",
                    active_page="upload",
                    key_configured=key_configured,
                    key_data=key_data,
                ), 500
            finally:
                # Always remove temporary student uploads immediately after evaluation
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass

            eval_id = uuid.uuid4().hex[:10]
            record = {
                "id": eval_id,
                "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "student_name": student_name or "Not Provided",
                "reg_number": reg_number or "Not Provided",
                "original_filename": secure_filename(uploaded_file.filename or "sheet"),
                **result,
            }
            save_evaluation_record(record, _eval_path())
            flash("OMR sheet evaluated successfully.", "success")
            return redirect(url_for("result_detail", eval_id=eval_id))

        return render_template(
            "upload.html",
            active_page="upload",
            key_configured=key_configured,
            key_data=key_data,
        )

    @app.route("/results")
    def results():
        """Display the most recent evaluation result and evaluation history selector."""
        evaluations = load_evaluations(_eval_path())
        current = evaluations[0] if evaluations else None
        return render_template(
            "results.html",
            active_page="results",
            evaluation=current,
            evaluations=evaluations,
        )

    @app.route("/results/<eval_id>")
    def result_detail(eval_id: str):
        """Display detailed evaluation breakdown for a specific sheet evaluation."""
        evaluations = load_evaluations(_eval_path())
        current = next((item for item in evaluations if item.get("id") == eval_id), None)
        if current is None:
            flash("Requested evaluation record was not found.", "error")
            return redirect(url_for("results"))
        return render_template(
            "results.html",
            active_page="results",
            evaluation=current,
            evaluations=evaluations,
        )

    @app.route("/download-omr")
    def download_omr():
        """Generate and serve the printable A4 OMR template PDF."""
        num_questions = int(app.config["NUM_QUESTIONS"])
        options = list(app.config["OPTIONS"])
        pdf_path = Path(app.config["GENERATED_FOLDER"]) / f"omr_sheet_{num_questions}q.pdf"
        generate_omr_pdf(pdf_path, num_questions=num_questions, options=options)
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=f"OMR_Answer_Sheet_{num_questions}Q.pdf",
            mimetype="application/pdf",
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
