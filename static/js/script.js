document.addEventListener("DOMContentLoaded", () => {
    // 1. Mobile sidebar toggle & outside-click dismissal
    const menuToggle = document.getElementById("menuToggle");
    const sidebar = document.getElementById("sidebar");
    if (menuToggle && sidebar) {
        menuToggle.addEventListener("click", (e) => {
            e.stopPropagation();
            sidebar.classList.toggle("open");
        });

        document.addEventListener("click", (e) => {
            if (
                sidebar.classList.contains("open") &&
                !sidebar.contains(e.target) &&
                !menuToggle.contains(e.target)
            ) {
                sidebar.classList.remove("open");
            }
        });

        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape") {
                sidebar.classList.remove("open");
            }
        });
    }

    // 2. Dismiss flash alerts
    document.querySelectorAll(".alert-close").forEach((btn) => {
        btn.addEventListener("click", () => {
            const alert = btn.closest(".alert");
            if (alert) alert.remove();
        });
    });

    // 3. Upload drag-and-drop + validation + live preview
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("omr_image");
    const browseBtn = document.getElementById("browseBtn");
    const previewBox = document.getElementById("previewBox");
    const previewImage = document.getElementById("previewImage");
    const previewFilename = document.getElementById("previewFilename");
    const previewMeta = document.getElementById("previewMeta");
    const clearFileBtn = document.getElementById("clearFileBtn");
    const uploadError = document.getElementById("uploadError");
    const uploadForm = document.getElementById("uploadForm");
    const evaluateBtn = document.getElementById("evaluateBtn");

    const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);
    const ALLOWED_EXTS = new Set(["jpg", "jpeg", "png"]);
    const MAX_BYTES = 10 * 1024 * 1024;

    const showUploadError = (msg) => {
        if (!uploadError) return;
        uploadError.textContent = msg;
        uploadError.hidden = false;
    };

    const clearUploadError = () => {
        if (!uploadError) return;
        uploadError.textContent = "";
        uploadError.hidden = true;
    };

    const clearPreview = () => {
        if (fileInput) fileInput.value = "";
        if (previewBox) previewBox.hidden = true;
        if (previewImage) previewImage.src = "";
    };

    const handleFileSelection = (file) => {
        clearUploadError();
        if (!file) {
            clearPreview();
            return;
        }

        const ext = file.name.includes(".")
            ? file.name.split(".").pop().toLowerCase()
            : "";

        if (!ALLOWED_EXTS.has(ext) || (file.type && !ALLOWED_TYPES.has(file.type))) {
            clearPreview();
            showUploadError("Unsupported file type. Please choose a JPG, JPEG, or PNG image.");
            return;
        }

        if (file.size > MAX_BYTES) {
            clearPreview();
            showUploadError("File exceeds the 10 MB size limit.");
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            if (previewImage) previewImage.src = e.target.result;
            if (previewFilename) previewFilename.textContent = file.name;
            if (previewMeta) {
                const kb = (file.size / 1024).toFixed(1);
                previewMeta.textContent = ` (${kb} KB)`;
            }
            if (previewBox) previewBox.hidden = false;
        };
        reader.readAsDataURL(file);
    };

    if (browseBtn && fileInput) {
        browseBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            fileInput.click();
        });
    }

    if (dropzone && fileInput) {
        dropzone.addEventListener("click", () => fileInput.click());

        dropzone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropzone.classList.add("dragover");
        });

        dropzone.addEventListener("dragleave", () => {
            dropzone.classList.remove("dragover");
        });

        dropzone.addEventListener("drop", (e) => {
            e.preventDefault();
            dropzone.classList.remove("dragover");
            const files = e.dataTransfer.files;
            if (files && files.length > 0) {
                fileInput.files = files;
                handleFileSelection(files[0]);
            }
        });

        fileInput.addEventListener("change", () => {
            handleFileSelection(fileInput.files[0]);
        });
    }

    if (clearFileBtn) {
        clearFileBtn.addEventListener("click", () => {
            clearUploadError();
            clearPreview();
        });
    }

    if (uploadForm && fileInput) {
        uploadForm.addEventListener("submit", (e) => {
            if (!fileInput.files || fileInput.files.length === 0) {
                e.preventDefault();
                showUploadError("Please select an OMR image before clicking Evaluate.");
                return;
            }
            if (evaluateBtn) {
                evaluateBtn.disabled = true;
                evaluateBtn.textContent = "Evaluating Sheet...";
            }
        });
    }

    // 4. Answer Key live counter and clear helper
    const answerKeyForm = document.getElementById("answerKeyForm");
    const keyCounter = document.getElementById("keyCounter");
    const clearKeyBtn = document.getElementById("clearKeyBtn");

    if (answerKeyForm && keyCounter) {
        const totalQuestions = answerKeyForm.querySelectorAll(".question-item").length;
        const updateCounter = () => {
            const checkedCount = answerKeyForm.querySelectorAll("input[type='radio']:checked").length;
            keyCounter.textContent = `Selected: ${checkedCount} / ${totalQuestions}`;
        };

        answerKeyForm.addEventListener("change", updateCounter);

        if (clearKeyBtn) {
            clearKeyBtn.addEventListener("click", () => {
                answerKeyForm.querySelectorAll("input[type='radio']").forEach((r) => {
                    r.checked = false;
                });
                updateCounter();
            });
        }
    }

    // 5. Evaluation history selector
    const evalSelector = document.getElementById("evalSelector");
    if (evalSelector) {
        evalSelector.addEventListener("change", () => {
            if (evalSelector.value) {
                window.location.href = evalSelector.value;
            }
        });
    }
});
