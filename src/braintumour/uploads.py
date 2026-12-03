"""Validation and sanitising of user-supplied images (gallery uploads and camera captures).

Nothing here writes to disk or logs image content. The returned image is a fresh pixel-only copy:
EXIF orientation is applied first (so the server sees what the browser previewed), then all metadata
(EXIF, GPS, ICC, XMP, text chunks) is dropped by rebuilding the image from its pixel array.

There is no validated MRI-suitability check in this project. `decode_upload` only rejects files that are not
decodable still images or are effectively blank; it cannot tell whether an image is a brain MRI slice.
"""
import io
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
MIN_SIDE = 32
MAX_SIDE = 8000
MAX_PIXELS = 40_000_000
BLANK_STD = 2.0  # grey-level standard deviation below which an image is treated as blank
BLANK_RANGE = 8  # grey-level max-min below which an image is treated as blank

SUITABILITY_NOTE = (
    "This app cannot verify whether an upload is a suitable brain MRI slice. "
    "A high score does not establish suitability."
)


@dataclass
class UploadProblem(Exception):
    status: int
    code: str
    message: str


@dataclass
class CleanImage:
    image: Image.Image  # RGB or L, no metadata
    width: int
    height: int
    source_format: str


def decode_upload(body: bytes) -> CleanImage:
    if not body:
        raise UploadProblem(400, "empty_upload", "No image was received.")
    if len(body) > MAX_BYTES:
        raise UploadProblem(413, "too_large_file", "The image is larger than 10 MB.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(body))
            fmt = im.format or "unknown"
            if fmt not in ALLOWED_FORMATS:
                raise UploadProblem(
                    415, "unsupported_type",
                    f"Unsupported image type ({fmt}). Use a single JPEG, PNG or WebP image.")
            if getattr(im, "n_frames", 1) > 1:
                raise UploadProblem(415, "animated_image", "Animated images are not supported. Use a single still image.")
            w, h = im.size
            if min(w, h) < MIN_SIDE:
                raise UploadProblem(422, "too_small", f"The image is too small ({w}×{h} px). Use at least {MIN_SIDE} px per side.")
            if max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
                raise UploadProblem(422, "too_many_pixels", f"The image is too large ({w}×{h} px). Use at most {MAX_SIDE} px per side.")
            im.load()  # full decode: catches truncated / corrupt data
            im = ImageOps.exif_transpose(im)  # match the orientation the browser displayed
    except UploadProblem:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise UploadProblem(415, "unreadable_image", "This file could not be read as a JPEG, PNG or WebP image.")
    except (OSError, ValueError, SyntaxError):
        raise UploadProblem(422, "corrupt_image", "The image appears to be corrupt or incomplete.")

    mode = "L" if im.mode in ("L", "LA", "I", "I;16", "1") else "RGB"
    arr = np.asarray(im.convert(mode))
    clean = Image.fromarray(arr, mode=mode)  # pixels only: no EXIF / ICC / XMP / text chunks

    grey = arr if arr.ndim == 2 else arr.mean(axis=2)
    if grey.std() < BLANK_STD or int(grey.max()) - int(grey.min()) < BLANK_RANGE:
        raise UploadProblem(422, "blank_image", "The image looks blank (almost no variation in brightness).")

    return CleanImage(image=clean, width=clean.width, height=clean.height, source_format=fmt)
