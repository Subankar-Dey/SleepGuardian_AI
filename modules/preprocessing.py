"""Safe JPEG/PNG loading and optional low-light contrast enhancement."""

from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from utils import config as cfg


__all__ = ["load_image", "preprocess_image"]


def load_image(contents: bytes) -> np.ndarray:
    """
    Load JPEG/PNG bytes as an orientation-corrected RGB uint8 array.

    Enforces configured upload and pixel limits, preserves aspect ratio,
    and composites transparent images onto a neutral gray background.
    """
    if not isinstance(contents, bytes):
        raise TypeError("Image contents must be bytes.")

    if not contents:
        raise ValueError("The uploaded file is empty.")

    max_bytes = int(cfg.MAX_IMAGE_MB * 1024 * 1024)
    max_pixels = int(cfg.MAX_IMAGE_PIXELS)
    max_side = int(cfg.MAX_IMAGE_SIDE)

    if min(max_bytes, max_pixels, max_side) <= 0:
        raise ValueError("Image limits in utils.config must be positive.")

    if len(contents) > max_bytes:
        raise ValueError(
            f"Image exceeds the {cfg.MAX_IMAGE_MB} MB upload limit."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            # Inspect dimensions before loading the full pixel array.
            # verify() checks file integrity without retaining decoded pixels.
            with Image.open(BytesIO(contents)) as probe:
                if probe.format not in {"JPEG", "PNG"}:
                    raise ValueError("Upload a genuine JPEG or PNG image.")

                width, height = probe.size
                if width <= 0 or height <= 0:
                    raise ValueError("Image dimensions must be positive.")

                if width * height > max_pixels:
                    raise ValueError(
                        f"Image exceeds the {max_pixels:,}-pixel limit."
                    )

                if getattr(probe, "is_animated", False):
                    raise ValueError(
                        "Animated PNG files are not supported. "
                        "Upload a single-frame image."
                    )

                probe.verify()

            # Pillow requires reopening after verify().
            with Image.open(BytesIO(contents)) as source:
                upright = ImageOps.exif_transpose(source)

                # Preserve transparency, including palette PNG transparency,
                # until the background has been composited.
                has_transparency = (
                    "A" in upright.getbands()
                    or "transparency" in upright.info
                )

                working = upright.convert(
                    "RGBA" if has_transparency else "RGB"
                )
                working.thumbnail(
                    (max_side, max_side),
                    Image.Resampling.LANCZOS,
                )

                if has_transparency:
                    background = Image.new(
                        "RGBA",
                        working.size,
                        (128, 128, 128, 255),
                    )
                    working = Image.alpha_composite(
                        background, working
                    ).convert("RGB")

                # Own the pixel data so it remains valid after Pillow closes.
                return np.array(working, dtype=np.uint8, copy=True)

    except (
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(
            "Image dimensions exceed Pillow's safe decoding limit."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(
            "Cannot decode this image. It may be corrupt or incomplete. "
            "Try another JPEG or PNG."
        ) from exc


def preprocess_image(
    image_rgb: np.ndarray,
    enhance_contrast: bool = False,
) -> np.ndarray:
    """
    Return an RGB uint8 image, optionally enhancing luminance with CLAHE.

    This does not convert ordinary RGB imagery into infrared imagery.
    """
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("image_rgb must be a NumPy array.")

    if (
        image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.shape[0] == 0
        or image_rgb.shape[1] == 0
    ):
        raise ValueError(
            "Expected a nonempty RGB image with shape (height, width, 3)."
        )

    if image_rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB image with uint8 pixel values.")

    if not enhance_contrast:
        return image_rgb.copy()

    clip_limit = float(cfg.CLAHE_CLIP_LIMIT)
    tile_size = tuple(int(value) for value in cfg.CLAHE_TILE_SIZE)

    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("CLAHE_CLIP_LIMIT must be positive and finite.")

    if len(tile_size) != 2 or any(value <= 0 for value in tile_size):
        raise ValueError("CLAHE_TILE_SIZE must contain two positive integers.")

    try:
        lab = cv2.cvtColor(
            np.ascontiguousarray(image_rgb),
            cv2.COLOR_RGB2LAB,
        )
        luminance, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_size,
        )
        enhanced_lab = cv2.merge(
            (
                clahe.apply(luminance),
                a_channel,
                b_channel,
            )
        )

        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    except cv2.error as exc:
        raise ValueError(
            "OpenCV could not apply contrast enhancement to this image."
        ) from exc
