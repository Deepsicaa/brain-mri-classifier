"""Upload validation (no server needed) and parity between upload and example inference."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from braintumour.config import CHECKPOINTS, REPORTS
from braintumour.uploads import MAX_BYTES, UploadProblem, decode_upload


def encode(im, fmt, **kw):
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def noise(w=128, h=96, mode="L"):
    rng = np.random.default_rng(0)
    shape = (h, w) if mode == "L" else (h, w, 3)
    return Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8), mode=mode)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_accepts_supported_formats(fmt):
    c = decode_upload(encode(noise(mode="RGB"), fmt))
    assert (c.width, c.height) == (128, 96) and c.source_format == fmt


@pytest.mark.parametrize("data,code", [
    (b"", "empty_upload"),
    (b"not an image at all", "unreadable_image"),
    (b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64, "unreadable_image"),  # MP4 header
    (b"DICM".rjust(132, b"\x00") + b"\x00" * 64, "unreadable_image"),  # DICOM preamble
])
def test_rejects_non_images(data, code):
    with pytest.raises(UploadProblem) as e:
        decode_upload(data)
    assert e.value.code == code


def test_rejects_gif_and_bmp():
    for fmt in ["GIF", "BMP"]:
        with pytest.raises(UploadProblem) as e:
            decode_upload(encode(noise(), fmt))
        assert e.value.code == "unsupported_type"


def test_rejects_truncated_jpeg():
    data = encode(noise(512, 512), "JPEG")
    with pytest.raises(UploadProblem) as e:
        decode_upload(data[: len(data) // 2])
    assert e.value.code in {"corrupt_image", "unreadable_image"}


def test_rejects_blank_and_tiny_and_huge():
    with pytest.raises(UploadProblem) as e:
        decode_upload(encode(Image.new("L", (200, 200), 128), "PNG"))
    assert e.value.code == "blank_image"
    with pytest.raises(UploadProblem) as e:
        decode_upload(encode(noise(20, 20), "PNG"))
    assert e.value.code == "too_small"
    with pytest.raises(UploadProblem) as e:
        decode_upload(b"\xff" * (MAX_BYTES + 1))
    assert e.value.code == "too_large_file"
    with pytest.raises(UploadProblem) as e:
        decode_upload(encode(Image.new("L", (9000, 40)), "PNG"))
    assert e.value.code == "too_many_pixels"


def test_strips_metadata_and_applies_exif_orientation():
    im = noise(120, 60, "RGB")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° CW on display
    exif[0x010F] = "SecretCamCo"
    data = encode(im, "JPEG", exif=exif.tobytes(), quality=95)
    c = decode_upload(data)
    assert (c.width, c.height) == (60, 120)  # orientation applied, as the browser shows it
    assert not c.image.info and len(c.image.getexif()) == 0
    out = encode(c.image, "PNG")
    assert b"SecretCamCo" not in out


@pytest.mark.skipif(not (CHECKPOINTS / "selected.pt").exists() or not (REPORTS / "splits.csv").exists(),
                    reason="no checkpoint / splits")
def test_upload_matches_example_prediction():
    """Uploading a held-out image (original bytes) gives the same scores as the example viewer."""
    from braintumour.data import resolve_data_dir
    from braintumour.inference import Predictor
    try:
        data_dir = resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("dataset location unknown")
    rel = pd.read_csv(REPORTS / "splits.csv").query("split == 'test'").iloc[0].rel_path
    path = Path(data_dir) / rel
    pred = Predictor(CHECKPOINTS / "selected.pt", device="cpu")
    ref = pred.predict_image(path)
    up = pred.predict_image(decode_upload(path.read_bytes()).image)
    assert up["label"] == ref["label"]
    for k in ref["probs"]:
        assert abs(up["probs"][k] - ref["probs"][k]) < 1e-5
