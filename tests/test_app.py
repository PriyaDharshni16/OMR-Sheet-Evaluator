"""Integration tests for Flask routes, upload validation, and persistence."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from app import create_app
from sheet_generator import render_synthetic_omr_image

SAMPLE_KEY: dict[str, str] = {
    "1": "A", "2": "C", "3": "B", "4": "D", "5": "A",
    "6": "B", "7": "C", "8": "D", "9": "B", "10": "A",
    "11": "D", "12": "C", "13": "A", "14": "B", "15": "D",
    "16": "C", "17": "A", "18": "D", "19": "B", "20": "C",
}


@pytest.fixture()
def app_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "UPLOAD_FOLDER": tmp_path / "uploads",
        "GENERATED_FOLDER": tmp_path / "generated",
        "DATA_FOLDER": tmp_path / "data",
        "ANSWER_KEY_FILE": tmp_path / "data" / "answer_key.json",
        "EVALUATIONS_FILE": tmp_path / "data" / "evaluations.json",
    }


@pytest.fixture()
def client(app_paths: dict[str, Path]):
    app = create_app(
        {
            "TESTING": True,
            **{k: str(v) for k, v in app_paths.items()},
        }
    )
    with app.test_client() as test_client:
        yield test_client


def _png_bytes_from_answers(answers: dict[int | str, str | list[str]]) -> bytes:
    img = render_synthetic_omr_image(answers=answers)
    success, encoded = cv2.imencode(".png", img)
    assert success
    return encoded.tobytes()


def test_dashboard_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AI-Powered OMR Sheet Evaluation System" in resp.data
    assert b"Total Evaluated Sheets" in resp.data


def test_download_omr_pdf(client):
    resp = client.get("/download-omr")
    assert resp.status_code == 200
    assert resp.mimetype == "application/pdf"
    assert resp.data.startswith(b"%PDF-")


def test_answer_key_save_edit_and_persistence_across_restarts(app_paths: dict[str, Path]):
    config_dict = {
        "TESTING": True,
        **{k: str(v) for k, v in app_paths.items()},
    }
    app1 = create_app(config_dict)
    with app1.test_client() as client1:
        form_data = {f"q_{q}": ans for q, ans in SAMPLE_KEY.items()}
        form_data["action"] = "save"
        resp = client1.post("/answer-key", data=form_data, follow_redirects=True)
        assert resp.status_code == 200
        assert b"Answer key saved successfully" in resp.data

        # Edit Q1 from A to D and save again
        form_data["q_1"] = "D"
        resp_edit = client1.post("/answer-key", data=form_data, follow_redirects=True)
        assert resp_edit.status_code == 200

    # Simulate fresh application restart reading from the same persistent JSON file
    app2 = create_app(config_dict)
    with app2.test_client() as client2:
        resp = client2.get("/answer-key")
        assert resp.status_code == 200
        assert b"Selected: 20 / 20" in resp.data
        assert b'name="q_1"\n                                    value="D"\n                                    checked' in resp.data


def test_incomplete_answer_key_rejected(client):
    resp = client.post("/answer-key", data={"action": "save", "q_1": "A"})
    assert resp.status_code == 400
    assert b"Please select an option for all 20 questions" in resp.data


def test_load_sample_answer_key(client):
    resp = client.post(
        "/answer-key",
        data={"action": "load_sample"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Selected: 20 / 20" in resp.data


def test_upload_rejects_invalid_extension_mime_and_spoofed_bytes(client):
    client.post("/answer-key", data={"action": "load_sample"})

    # 1. Missing file
    resp_empty = client.post("/upload", data={}, content_type="multipart/form-data")
    assert resp_empty.status_code == 400
    assert b"Please choose an OMR sheet image" in resp_empty.data

    # 2. Invalid extension
    resp_txt = client.post(
        "/upload",
        data={"omr_image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp_txt.status_code == 400
    assert b"Unsupported file format" in resp_txt.data

    # 3. Invalid MIME type even with .png extension
    resp_mime = client.post(
        "/upload",
        data={"omr_image": (io.BytesIO(b"\x89PNG\r\n\x1a\n"), "badmime.png", "image/gif")},
        content_type="multipart/form-data",
    )
    assert resp_mime.status_code == 400
    assert b"Unsupported MIME type" in resp_mime.data

    # 4. Spoofed .png extension with non-PNG bytes
    resp_fake = client.post(
        "/upload",
        data={"omr_image": (io.BytesIO(b"not a real png"), "fake.png")},
        content_type="multipart/form-data",
    )
    assert resp_fake.status_code == 400
    assert b"does not match a valid JPG or PNG image" in resp_fake.data


def test_full_evaluation_workflow_and_temp_upload_cleanup(
    client, app_paths: dict[str, Path]
):
    client.post("/answer-key", data={"action": "load_sample"})

    student_answers: dict[int, str | list[str]] = {
        int(k): v for k, v in SAMPLE_KEY.items()
    }
    student_answers[1] = "B"            # incorrect
    student_answers[2] = ""             # unanswered
    student_answers[3] = ["A", "B"]     # multiple-marked

    png_bytes = _png_bytes_from_answers(student_answers)
    resp = client.post(
        "/upload",
        data={
            "student_name": "Priya Verma",
            "reg_number": "REG-2026-108",
            "omr_image": (io.BytesIO(png_bytes), "priya_sheet.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert resp.status_code == 200
    assert b"Priya Verma" in resp.data
    assert b"REG-2026-108" in resp.data
    assert b"17" in resp.data
    assert b"85.0%" in resp.data
    assert b"Flagged: Multiple Marked" in resp.data

    # Temporary uploaded image must be cleaned up immediately
    leftover_uploads = [
        p for p in app_paths["UPLOAD_FOLDER"].iterdir() if p.name != ".gitkeep"
    ]
    assert leftover_uploads == []

    # Dashboard reflects updated count
    dash = client.get("/")
    assert dash.status_code == 200
    assert b"Priya Verma" in dash.data


def test_jpeg_upload_and_corrupted_jpeg_handling(client, app_paths: dict[str, Path]):
    client.post("/answer-key", data={"action": "load_sample"})

    # 1. Valid JPEG upload evaluates cleanly
    img = render_synthetic_omr_image(answers=SAMPLE_KEY)
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    resp_ok = client.post(
        "/upload",
        data={
            "student_name": "Kiran Rao",
            "reg_number": "REG-JPG-01",
            "omr_image": (io.BytesIO(encoded.tobytes()), "scan.jpg"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp_ok.status_code == 200
    assert b"Kiran Rao" in resp_ok.data
    assert b"100.0%" in resp_ok.data

    # 2. Corrupted JPEG (valid JPEG magic bytes, truncated payload) returns 422 and cleans up
    corrupted = b"\xff\xd8\xff\xe0corrupted-truncated-jpeg"
    resp_bad = client.post(
        "/upload",
        data={"omr_image": (io.BytesIO(corrupted), "broken.jpeg")},
        content_type="multipart/form-data",
    )
    assert resp_bad.status_code == 422
    assert b"Unable to read image data" in resp_bad.data

    leftover_uploads = [
        p for p in app_paths["UPLOAD_FOLDER"].iterdir() if p.name != ".gitkeep"
    ]
    assert leftover_uploads == []


def test_unreadable_sheet_returns_error_and_cleans_up(
    client, app_paths: dict[str, Path]
):
    client.post("/answer-key", data={"action": "load_sample"})

    blank = np.full((800, 600, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", blank)
    assert ok

    resp = client.post(
        "/upload",
        data={"omr_image": (io.BytesIO(encoded.tobytes()), "blank.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 422
    assert b"Could not detect all 4 corner alignment markers" in resp.data

    leftover_uploads = [
        p for p in app_paths["UPLOAD_FOLDER"].iterdir() if p.name != ".gitkeep"
    ]
    assert leftover_uploads == []


def test_security_oversized_upload_traversal_and_static_exposure(
    app_paths: dict[str, Path]
):
    small_limit_app = create_app(
        {
            "TESTING": True,
            "MAX_CONTENT_LENGTH": 1024,  # 1 KB limit for test
            **{k: str(v) for k, v in app_paths.items()},
        }
    )
    with small_limit_app.test_client() as test_client:
        test_client.post("/answer-key", data={"action": "load_sample"})

        # Oversized upload must be rejected (413 -> redirect with flash error)
        oversized = b"\x89PNG\r\n\x1a\n" + b"0" * 2048
        resp_big = test_client.post(
            "/upload",
            data={"omr_image": (io.BytesIO(oversized), "large.png")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert resp_big.status_code == 200
        assert b"too large" in resp_big.data

        # Directory traversal filename must not leak outside UPLOAD_FOLDER
        resp_trav = test_client.post(
            "/upload",
            data={"omr_image": (io.BytesIO(b"bad"), "../../outside.txt")},
            content_type="multipart/form-data",
        )
        assert resp_trav.status_code == 400
        assert not (app_paths["UPLOAD_FOLDER"].parent / "outside.txt").exists()

        # Uploaded files must never be exposed via static URLs
        assert test_client.get("/uploads/sample.png").status_code == 404


def test_evaluation_history_persistence_and_results_routes(app_paths: dict[str, Path]):
    cfg = {
        "TESTING": True,
        **{k: str(v) for k, v in app_paths.items()},
    }
    sample_png = (config.SAMPLE_FOLDER / "sample_omr.png").read_bytes()

    app1 = create_app(cfg)
    with app1.test_client() as client1:
        client1.post("/answer-key", data={"action": "load_sample"})
        resp = client1.post(
            "/upload",
            data={
                "student_name": "<script>alert(1)</script> Aarav",
                "reg_number": "REG-001",
                "omr_image": (io.BytesIO(sample_png), "sample_omr.png"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        assert resp.status_code == 200
        assert b"16" in resp.data
        assert b"80.0%" in resp.data
        # XSS script tag must be HTML-escaped by Jinja2
        assert b"<script>alert(1)</script>" not in resp.data
        assert b"&lt;script&gt;alert(1)&lt;/script&gt;" in resp.data

    # New app instance simulates restart; evaluation history & results routes persist
    app2 = create_app(cfg)
    with app2.test_client() as client2:
        dash = client2.get("/")
        assert dash.status_code == 200
        assert b"80.0%" in dash.data

        res_page = client2.get("/results")
        assert res_page.status_code == 200
        assert b"Flagged: Multiple Marked" in res_page.data

        missing = client2.get("/results/doesnotexist", follow_redirects=True)
        assert missing.status_code == 200
        assert b"Requested evaluation record was not found" in missing.data
