# AI-Powered OMR Sheet Evaluation System

A complete, beginner-friendly web application that automatically evaluates multiple-choice Optical Mark Recognition (OMR) answer sheets using **Python**, **Flask**, **OpenCV**, **NumPy**, and **ReportLab** — running 100% locally with no paid APIs or external AI services.

---

## 1. Project Overview

The **AI-Powered OMR Sheet Evaluation System** enables educators, students, and institutions to generate printable A4 OMR answer sheets, configure an active answer key, upload scanned or photographed answer sheets, and obtain instant, question-by-question grading with detailed score analytics.

---

## 2. Problem Statement

Manual checking of multiple-choice OMR sheets is slow, repetitive, and prone to human error, while commercial OMR hardware scanners are expensive for small classrooms, coaching centers, and academic projects. This system solves that problem using standard computer vision techniques to evaluate sheets uploaded as ordinary PNG or JPEG images.

---

## 3. Project Objectives

- Generate standardized, printable A4 OMR sheets with corner alignment markers as downloadable PDFs.
- Build an automated OpenCV image-processing pipeline to align sheets and measure bubble fill ratios.
- Reliably distinguish between **correct**, **incorrect**, **unanswered (blank)**, and **multiple-marked** answers.
- Provide a clean, responsive web dashboard for managing answer keys, uploading sheets, and inspecting results.
- Include automated unit and integration tests using `pytest` with synthetic OMR sheets.

---

## 4. Key Features

- **Printable A4 OMR Generator**: Downloads a crisp A4 PDF (`20` questions, options `A–D` by default; configurable in `config.py`) containing student name/registration fields, instructions, and 4 corner concentric square alignment markers.
- **Real OpenCV Evaluation Pipeline**:
  - Perspective and rotation correction using 4-corner fiducial alignment markers.
  - Adaptive Gaussian thresholding to handle uneven lighting.
  - Inner-circle pixel fill-ratio computation (`BUBBLE_FILL_THRESHOLD = 0.45`).
  - Safe failure handling: refuses to guess if the 4 alignment markers cannot be detected reliably.
- **Persistent Answer Key & History**: Create, load sample key, edit, and save the active answer key (`data/answer_key.json`) and evaluation history (`data/evaluations.json`) using locked atomic JSON writes.
- **Automatic Scoring & Flagging**:
  - Correct answer: `+1` mark
  - Incorrect answer: `0` marks
  - Unanswered question: `0` marks
  - Multiple-marked question: `0` marks and **flagged for review**
- **Secure Upload Handling**: Validates file extensions (`.jpg`, `.jpeg`, `.png`), MIME types, file signature magic bytes, and size limits (`10 MB`), and deletes temporary uploaded images immediately after evaluation.

---

## 5. Technologies Used

| Layer | Technology |
|---|---|
| Backend Framework | Python 3.12, Flask |
| Computer Vision | OpenCV (`opencv-python`), NumPy |
| PDF Generation | ReportLab |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Testing | Pytest |

---

## 6. System Architecture & Detection Thresholds

### Processing Pipeline

1. **Image Ingestion & Validation**: Reads the uploaded JPG/PNG securely.
2. **Grayscale & Smoothing**: Converts BGR to grayscale and applies Gaussian blur (`(5, 5)`).
3. **Alignment Marker Detection**: Locates the 4 concentric square corner fiducial markers (with a solid-square fallback) using contour hierarchy and geometric validation.
4. **Perspective Warp**: Maps the 4 detected marker centers onto a canonical `1000 x 1504` pixel coordinate frame via `cv2.getPerspectiveTransform` and `cv2.warpPerspective`.
5. **Adaptive Thresholding**: Applies `cv2.adaptiveThreshold` (`ADAPTIVE_BLOCK_SIZE = 55`, `ADAPTIVE_C = 22`) to isolate dark ink from background lighting gradients.
6. **Template Bubble Sampling**: Reads exact bubble coordinates from `sheet_generator.compute_sheet_layout()` and samples the inner `72%` radius (`BUBBLE_INNER_RADIUS_RATIO = 0.72`) so the printed circular border does not inflate empty bubble scores.
7. **Classification & Scoring**:
   - `0` bubbles `>= 0.45` &rarr; **Unanswered**
   - `1` bubble `>= 0.45` &rarr; **Selected option** (compared against answer key)
   - `2+` bubbles `>= 0.45` &rarr; **Multiple-Marked** (flagged for review)

### Configurable Thresholds (`config.py`)

| Constant | Default | Purpose |
|---|---|---|
| `DEFAULT_NUM_QUESTIONS` | `20` | Number of questions on the OMR sheet and UI |
| `DEFAULT_OPTIONS` | `("A", "B", "C", "D")` | Selectable choices per question |
| `BUBBLE_INNER_RADIUS_RATIO` | `0.72` | Inner fraction of bubble radius sampled |
| `BUBBLE_FILL_THRESHOLD` | `0.45` | Minimum dark-pixel ratio (`0.0–1.0`) to count as marked |
| `ADAPTIVE_BLOCK_SIZE` | `55` | Neighborhood window for adaptive lighting compensation |
| `ADAPTIVE_C` | `22` | Contrast offset subtracted from local mean intensity |

---

## 7. Project Folder Structure

```text
OMR-Sheet-Evaluator/
├── app.py                  # Flask routes, upload security, and JSON persistence
├── omr.py                  # OpenCV image processing and scoring pipeline
├── sheet_generator.py      # Shared A4 layout geometry, ReportLab PDF & synthetic renderer
├── config.py               # Configurable thresholds, paths, and marking rules
├── pytest.ini              # Pytest configuration (pythonpath and testpaths)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Git ignore rules
├── templates/
│   ├── base.html           # Shared sidebar layout and flash messages
│   ├── index.html          # Dashboard overview and recent results
│   ├── upload.html         # Upload form with drag-and-drop and preview
│   ├── answer_key.html     # Interactive 20-question answer key editor
│   └── results.html        # Detailed score cards and question-wise table
├── static/
│   ├── css/style.css       # Navy & purple academic dashboard theme
│   └── js/script.js        # Preview, validation, and form helpers
├── sample/
│   ├── sample_omr.pdf      # Printable blank A4 OMR sheet
│   ├── sample_omr.png      # Sample filled OMR sheet for quick testing
│   └── sample_answer_key.json
├── tests/
│   ├── test_omr.py         # OpenCV pipeline and threshold tests
│   └── test_app.py         # Flask routes, security, and persistence tests
├── uploads/                # Temporary upload staging (auto-cleaned after evaluation)
├── generated/              # Generated PDF templates
└── data/                   # Persistent answer_key.json and evaluations.json
```

---

## 8. Installation Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/OMR-Sheet-Evaluator.git
   cd OMR-Sheet-Evaluator
   ```

2. **Create and activate a virtual environment**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## 9. How to Run the Project

Start the Flask web server:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 10. How to Use the Application

1. **Download OMR Sheet**: Click **Download OMR Sheet (PDF)** in the sidebar to print blank A4 answer sheets.
2. **Set Answer Key**: Open **Answer Key**, choose the correct options for Q01–Q20 (or click **Load Sample Key**), and click **Save Answer Key**.
3. **Upload & Evaluate**: Open **Upload OMR Sheet**, enter optional student details, upload `sample/sample_omr.png` (or your scanned sheet), preview it, and click **Evaluate OMR Sheet**.
4. **Inspect Results**: View total marks, percentage, question-wise status badges, fill-ratio percentages, and any multiple-marked questions flagged for review.

---

## 11. Screenshots

> Add screenshots of your running dashboard here before publishing to GitHub (e.g., store images inside a `docs/screenshots/` folder):
>
> - `Dashboard Overview`
> - `Answer Key Editor`
> - `Upload & Preview`
> - `Detailed Evaluation Results`

---

## 12. Testing Instructions

Run the full Pytest suite (covering marker detection, perspective correction, correct/incorrect/blank/multiple-marked bubbles, upload security validation, and Flask routes):

```bash
python -m pytest -v
```

---

## 13. Known Limitations

- **Image Quality & Lighting**: Severe shadows, lens glare, motion blur, or low-resolution photographs may prevent reliable detection of the 4 corner markers or inflate fill ratios.
- **Sheet Integrity & Orientation**: Folded, torn, or heavily skewed sheets (especially upside-down `180°` or `>45°` rotation, or cropped corner markers) will trigger a detection error rather than guessing answers.
- **Bubble Marking Discipline**: Very faint pencil ticks, X-marks that cover little area, or eraser smudges darker than `45%` inner fill may be misclassified.
- **Deployment Scope**: Built for local/classroom evaluation; before exposing publicly on a multi-user server, configure `FLASK_SECRET_KEY`, add CSRF protection, and run behind a production WSGI server.

---

## 14. Future Enhancements

- Batch ZIP upload to grade an entire classroom of OMR sheets at once.
- CSV / Excel export of student scores and item analysis.
- Optional OCR / barcode support to read student registration numbers directly from the sheet.
- Support for negative marking schemes (e.g., `-0.25` for wrong answers).

---

## 15. Author

- **Name**: `[Your Name]`
- **GitHub**: `[https://github.com/your-username]`
- **Email**: `[your.email@example.com]`
