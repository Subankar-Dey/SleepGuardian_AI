"""Image loading and conservative night-time pose preprocessing."""

from __future__ import annotations

from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from utils import config as cfg


__all__ = [
    "load_image",
    "preprocess_image",
    "preprocess_pose_image",
]


def load_image(contents: bytes) -> np.ndarray:
    """Load JPEG/PNG bytes as an orientation-corrected RGB uint8 array."""
    if not isinstance(contents, bytes):
        raise TypeError("Image contents must be bytes.")

    if not contents:
        raise ValueError("The uploaded file is empty.")

    max_bytes = int(cfg.MAX_IMAGE_MB * 1024 * 1024)
    max_pixels = int(cfg.MAX_IMAGE_PIXELS)
    max_side = int(cfg.MAX_IMAGE_SIDE)

    if min(max_bytes, max_pixels, max_side) <= 0:
        raise ValueError(
            "Image limits in utils.config must be positive."
        )

    if len(contents) > max_bytes:
        raise ValueError(
            f"Image exceeds the {cfg.MAX_IMAGE_MB} MB upload limit."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            with Image.open(BytesIO(contents)) as probe:
                if probe.format not in {"JPEG", "PNG"}:
                    raise ValueError(
                        "Upload a genuine JPEG or PNG image."
                    )

                width, height = probe.size

                if width <= 0 or height <= 0:
                    raise ValueError(
                        "Image dimensions must be positive."
                    )

                if width * height > max_pixels:
                    raise ValueError(
                        f"Image exceeds the "
                        f"{max_pixels:,}-pixel limit."
                    )

                if getattr(probe, "is_animated", False):
                    raise ValueError(
                        "Animated PNG files are not supported. "
                        "Upload a single-frame image."
                    )

                probe.verify()

            with Image.open(BytesIO(contents)) as source:
                upright = ImageOps.exif_transpose(source)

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
                        background,
                        working,
                    ).convert("RGB")

                return np.array(
                    working,
                    dtype=np.uint8,
                    copy=True,
                )

    except (
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(
            "Image dimensions exceed Pillow's safe decoding limit."
        ) from exc

    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
    ) as exc:
        raise ValueError(
            "Cannot decode this image. It may be corrupt or incomplete. "
            "Try another JPEG or PNG."
        ) from exc


def _validate_rgb_uint8(image_rgb: np.ndarray) -> None:
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("image_rgb must be a NumPy array.")

    if (
        image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.shape[0] == 0
        or image_rgb.shape[1] == 0
    ):
        raise ValueError(
            "Expected a nonempty RGB image with shape "
            "(height, width, 3)."
        )

    if image_rgb.dtype != np.uint8:
        raise ValueError(
            "Expected an RGB image with uint8 pixel values."
        )


def _validate_enhancement_config() -> None:
    gamma = float(cfg.NIGHT_POSE_GAMMA)

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(
            "NIGHT_POSE_GAMMA must be positive and finite."
        )

    if not (
        cfg.NIGHT_POSE_MIN_GAMMA
        <= gamma
        <= cfg.NIGHT_POSE_MAX_GAMMA
    ):
        raise ValueError(
            "NIGHT_POSE_GAMMA is outside its configured safe range."
        )

    clip_limit = float(cfg.NIGHT_POSE_CLAHE_CLIP_LIMIT)

    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError(
            "NIGHT_POSE_CLAHE_CLIP_LIMIT must be positive and finite."
        )

    tile_size = tuple(
        int(value)
        for value in cfg.NIGHT_POSE_CLAHE_TILE_SIZE
    )

    if len(tile_size) != 2 or any(value <= 0 for value in tile_size):
        raise ValueError(
            "NIGHT_POSE_CLAHE_TILE_SIZE must contain "
            "two positive integers."
        )

    if cfg.NIGHT_POSE_DENOISE_KERNEL < 0:
        raise ValueError(
            "NIGHT_POSE_DENOISE_KERNEL cannot be negative."
        )

    if cfg.NIGHT_POSE_DENOISE_KERNEL % 2 == 0:
        raise ValueError(
            "NIGHT_POSE_DENOISE_KERNEL must be odd."
        )


def _apply_gamma(
    luminance: np.ndarray,
    gamma: float,
) -> np.ndarray:
    normalized = luminance.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)


def _night_pose_enhancement(
    image_rgb: np.ndarray,
) -> np.ndarray:
    """Apply bounded enhancement for pose inference only.

    The pipeline is intentionally conservative:
    1. estimate luminance,
    2. apply controlled gamma correction,
    3. apply limited CLAHE,
    4. optionally apply mild denoising,
    5. preserve chroma from the original image.

    This does not create an infrared image and does not guarantee
    improved MediaPipe detection.
    """
    _validate_enhancement_config()

    lab = cv2.cvtColor(
        np.ascontiguousarray(image_rgb),
        cv2.COLOR_RGB2LAB,
    )

    luminance, a_channel, b_channel = cv2.split(lab)

    mean_luminance = float(luminance.mean())

    if not np.isfinite(mean_luminance):
        raise ValueError(
            "Image luminance is not finite."
        )

    if mean_luminance <= cfg.NIGHT_POSE_DARK_MEAN_THRESHOLD:
        gamma = float(cfg.NIGHT_POSE_GAMMA)
    else:
        gamma = 1.0

    corrected_luminance = _apply_gamma(
        luminance,
        gamma,
    )

    clahe = cv2.createCLAHE(
        clipLimit=float(cfg.NIGHT_POSE_CLAHE_CLIP_LIMIT),
        tileGridSize=tuple(
            int(value)
            for value in cfg.NIGHT_POSE_CLAHE_TILE_SIZE
        ),
    )

    enhanced_luminance = clahe.apply(
        corrected_luminance
    )

    if cfg.NIGHT_POSE_DENOISE_KERNEL > 1:
        enhanced_luminance = cv2.GaussianBlur(
            enhanced_luminance,
            (
                cfg.NIGHT_POSE_DENOISE_KERNEL,
                cfg.NIGHT_POSE_DENOISE_KERNEL,
            ),
            0,
        )

    enhanced_lab = cv2.merge(
        (
            enhanced_luminance,
            a_channel,
            b_channel,
        )
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB,
    )

    return np.ascontiguousarray(
        enhanced_rgb,
        dtype=np.uint8,
    )


def preprocess_pose_image(
    image_rgb: np.ndarray,
    enabled: bool = False,
) -> np.ndarray:
    """Prepare the image sent to MediaPipe pose inference."""
    _validate_rgb_uint8(image_rgb)

    if not enabled:
        return image_rgb.copy()

    try:
        return _night_pose_enhancement(image_rgb)
    except cv2.error as exc:
        raise ValueError(
            "OpenCV could not apply night-time pose enhancement."
        ) from exc


def preprocess_image(
    image_rgb: np.ndarray,
    enhance_contrast: bool = False,
) -> np.ndarray:
    """Backward-compatible pose preprocessing entry point.

    Existing image and video callers use this function before MediaPipe.
    The original input array is never modified.
    """
    return preprocess_pose_image(
        image_rgb=image_rgb,
        enabled=enhance_contrast,
    )
