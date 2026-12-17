"""
validators.py
-------------
Input validation utilities for uploaded handwriting images and gait text files.
All validation is performed WITHOUT modifying the original uploaded file objects
so that inference preprocessing receives exactly the same bytes.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Limits ────────────────────────────────────────────────────────────────────
MAX_IMAGE_BYTES   = 20 * 1024 * 1024   # 20 MB
MAX_GAIT_BYTES    = 50 * 1024 * 1024   # 50 MB
MIN_IMAGE_DIM     = 10                  # pixels
MAX_IMAGE_DIM     = 8000                # pixels
ALLOWED_IMG_EXTS  = {".png", ".jpg", ".jpeg"}
ALLOWED_GAIT_EXTS = {".txt"}

# Minimum number of numeric values for the gait file to be usable
MIN_GAIT_VALUES   = 64


@dataclass
class ValidationResult:
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def add_error(self, msg: str) -> None:
        self.valid = False
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)


# ── Image validation ──────────────────────────────────────────────────────────

def validate_image(uploaded_file) -> ValidationResult:
    """
    Validate a Streamlit UploadedFile object for handwriting analysis.

    Checks performed (without consuming the file for inference):
    - Extension is in the allowed set
    - File is not empty
    - File size is within the limit
    - Bytes can be decoded as a valid image by Pillow
    - Image dimensions are within acceptable bounds
    - Image can be converted to RGB

    The uploaded_file seek position is reset to 0 after validation.
    """
    result = ValidationResult()

    # ── Extension check ───────────────────────────────────────────────────────
    filename: str = getattr(uploaded_file, "name", "") or ""
    suffix = ("." + filename.rsplit(".", 1)[-1]).lower() if "." in filename else ""
    if suffix not in ALLOWED_IMG_EXTS:
        result.add_error(
            f"Unsupported file type '{suffix}'. "
            f"Accepted formats: {', '.join(sorted(ALLOWED_IMG_EXTS))}."
        )
        return result  # cannot proceed further

    # ── Read bytes safely ─────────────────────────────────────────────────────
    try:
        uploaded_file.seek(0)
        raw = uploaded_file.read()
        uploaded_file.seek(0)
    except Exception as exc:
        logger.warning("Could not read uploaded image bytes: %s", exc)
        result.add_error("Could not read the uploaded file. Please try uploading again.")
        return result

    # ── Size checks ───────────────────────────────────────────────────────────
    if len(raw) == 0:
        result.add_error("The uploaded image file is empty.")
        return result

    if len(raw) > MAX_IMAGE_BYTES:
        result.add_error(
            f"File size ({len(raw) / 1024 / 1024:.1f} MB) exceeds the "
            f"{MAX_IMAGE_BYTES // 1024 // 1024} MB limit."
        )
        return result

    result.info["file_size_bytes"] = len(raw)
    result.info["file_size_kb"]    = round(len(raw) / 1024, 1)

    # ── Decode with Pillow ────────────────────────────────────────────────────
    try:
        from PIL import Image, UnidentifiedImageError
        img = Image.open(io.BytesIO(raw))
        img.verify()                 # detect truncated / corrupt files
        # Re-open after verify (verify() exhausts the stream)
        img = Image.open(io.BytesIO(raw))
    except Exception as exc:
        logger.warning("Pillow could not open image '%s': %s", filename, exc)
        result.add_error(
            "The file could not be opened as an image. "
            "It may be corrupt or not a valid PNG/JPEG."
        )
        return result

    w, h = img.size
    result.info["width"]  = w
    result.info["height"] = h
    result.info["mode"]   = img.mode

    # ── Dimension checks ──────────────────────────────────────────────────────
    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        result.add_error(
            f"Image dimensions ({w}×{h} px) are too small. "
            f"Minimum is {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px."
        )

    if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
        result.add_warning(
            f"Image dimensions ({w}×{h} px) are very large. "
            "The image will be resized to 224×224 px before inference."
        )

    # ── RGB conversion check ──────────────────────────────────────────────────
    try:
        img.convert("RGB")
    except Exception as exc:
        logger.warning("RGB conversion failed for '%s': %s", filename, exc)
        result.add_error("The image could not be converted to RGB format.")

    return result


# ── Gait file validation ──────────────────────────────────────────────────────

def validate_gait(uploaded_file) -> ValidationResult:
    """
    Validate a Streamlit UploadedFile object for gait analysis.

    Checks performed:
    - Extension is .txt
    - File is not empty and within size limit
    - Content can be decoded as UTF-8 text
    - Contains at least MIN_GAIT_VALUES numeric tokens
    - No NaN or infinite values

    Also returns parsed values in result.info["values"] (numpy array)
    for use in the visualization layer — these are the raw values
    BEFORE the preprocessing applied by preprocess_gait().

    The uploaded_file seek position is reset to 0 after validation.
    """
    result = ValidationResult()

    # ── Extension check ───────────────────────────────────────────────────────
    filename: str = getattr(uploaded_file, "name", "") or ""
    suffix = ("." + filename.rsplit(".", 1)[-1]).lower() if "." in filename else ""
    if suffix not in ALLOWED_GAIT_EXTS:
        result.add_error(
            f"Unsupported file type '{suffix}'. "
            "Gait data must be a plain text file (.txt)."
        )
        return result

    # ── Read bytes ────────────────────────────────────────────────────────────
    try:
        uploaded_file.seek(0)
        raw = uploaded_file.read()
        uploaded_file.seek(0)
    except Exception as exc:
        logger.warning("Could not read uploaded gait bytes: %s", exc)
        result.add_error("Could not read the uploaded file. Please try uploading again.")
        return result

    # ── Size checks ───────────────────────────────────────────────────────────
    if len(raw) == 0:
        result.add_error("The uploaded gait file is empty.")
        return result

    if len(raw) > MAX_GAIT_BYTES:
        result.add_error(
            f"File size ({len(raw) / 1024 / 1024:.1f} MB) exceeds the "
            f"{MAX_GAIT_BYTES // 1024 // 1024} MB limit."
        )
        return result

    result.info["file_size_bytes"] = len(raw)
    result.info["file_size_kb"]    = round(len(raw) / 1024, 1)

    # ── Decode ────────────────────────────────────────────────────────────────
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("latin-1")
            result.add_warning("File decoded using latin-1 (not UTF-8). Values may differ.")
        except Exception as exc:
            logger.warning("Could not decode gait file '%s': %s", filename, exc)
            result.add_error("The file could not be decoded as text.")
            return result

    # ── Tokenise ──────────────────────────────────────────────────────────────
    tokens = text.split()
    result.info["raw_token_count"] = len(tokens)

    if len(tokens) == 0:
        result.add_error("The file contains no numeric values.")
        return result

    # ── Parse floats ──────────────────────────────────────────────────────────
    parsed: list[float] = []
    bad_tokens = 0
    for tok in tokens:
        try:
            parsed.append(float(tok))
        except ValueError:
            bad_tokens += 1

    if bad_tokens > 0:
        pct = bad_tokens / len(tokens) * 100
        if bad_tokens == len(tokens):
            result.add_error(
                "The file contains no parseable numeric values. "
                "Ensure the gait file is a plain-text file with whitespace-separated numbers."
            )
            return result
        result.add_warning(
            f"{bad_tokens} token(s) ({pct:.1f}%) could not be parsed as numbers "
            "and were ignored."
        )

    vals = np.array(parsed, dtype=np.float32)

    # ── NaN / Inf check ───────────────────────────────────────────────────────
    n_nan = int(np.isnan(vals).sum())
    n_inf = int(np.isinf(vals).sum())
    if n_nan > 0:
        result.add_warning(
            f"{n_nan} NaN value(s) found in the data. "
            "They will be treated as zeros during preprocessing."
        )
        vals = np.nan_to_num(vals, nan=0.0)
    if n_inf > 0:
        result.add_warning(
            f"{n_inf} infinite value(s) found in the data. "
            "They will be clipped during preprocessing."
        )
        vals = np.nan_to_num(vals, posinf=0.0, neginf=0.0)

    # ── Minimum length ────────────────────────────────────────────────────────
    if len(vals) < MIN_GAIT_VALUES:
        result.add_error(
            f"The file contains only {len(vals)} usable value(s). "
            f"At least {MIN_GAIT_VALUES} numeric values are required for gait analysis."
        )
        return result

    result.info["values"]       = vals
    result.info["value_count"]  = len(vals)

    SEQ_LEN = 1024
    if len(vals) >= SEQ_LEN:
        result.info["sequence_note"] = (
            f"The file contains {len(vals)} values. "
            f"The model uses the first {SEQ_LEN} values."
        )
    else:
        pad = SEQ_LEN - len(vals)
        result.info["sequence_note"] = (
            f"The file contains {len(vals)} values. "
            f"Sequence will be zero-padded by {pad} samples to reach {SEQ_LEN}."
        )

    return result
