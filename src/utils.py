# ======================
# SHARED UTILITY FUNCS
# ======================


from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tifffile
import yaml
import cv2
from scipy.ndimage import gaussian_filter


# --- Resolve relative paths against a base directory (e.g. config.yaml's parent) ---

def resolve_path(path_value, base_dir):
    path = Path(path_value)
    return path if path.is_absolute() else (Path(base_dir) / path).resolve()


# --- Mask-aware (normalized-convolution) Gaussian blur ---

def masked_gaussian_filter(array, mask, sigma):
    """Apply Gaussian blur strictly inside `mask` so invalid/background pixels never bleed in."""
    valid = np.asarray(mask, dtype=bool) & np.isfinite(array)
    if sigma <= 0:
        return np.where(valid, array, np.nan)
    weights = gaussian_filter(valid.astype(np.float32), sigma=sigma)
    numerator = gaussian_filter(np.where(valid, array, 0.0).astype(np.float32), sigma=sigma)
    return np.where(valid & (weights > 1e-6), numerator / np.maximum(weights, 1e-9), np.nan)


# --- Load configuration ---

def load_config(config_path="config.yaml"):

    # Convert the filename into a Path object
    config_path = Path(config_path)

    # Open and read the YAML file
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config


# --- Load ARW (Sony RAW), JPG, or TIFF image ---

def _load_arw(image_path):
    """Load a Sony .ARW RAW file as a strictly linear 16-bit RGB array in [0, 1]."""
    try:
        import rawpy
    except ImportError as exc:
        raise ImportError(
            "Loading .ARW RAW files requires 'rawpy'. Install it with: pip install rawpy"
        ) from exc

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with rawpy.imread(str(image_path)) as raw:
        # Strictly linear output: no gamma curve, no per-frame auto-brightening,
        # and fixed unity white balance so every frame uses identical scaling.
        rgb16 = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
        )

    return rgb16.astype(np.float32) / 65535.0


def _load_jpg(image_path, jpg_gamma=2.2):
    """Load a JPG image and apply approximate inverse-gamma linearization."""
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(image_path)

    # OpenCV loads color images as BGR
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        raise ValueError(f"Unsupported image type: {image.dtype}")

    return image ** jpg_gamma


def _load_tiff(image_path):
    """Load a linear TIFF image normalized to [0, 1]."""
    image = tifffile.imread(image_path)
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    if np.issubdtype(image.dtype, np.floating):
        return image.astype(np.float32)
    raise ValueError(f"Unsupported image type: {image.dtype}")


def load_image(image_path, image_format=None, jpg_gamma=2.2):
    """Read ONE image (Sony .ARW RAW, JPG, or TIFF) as a 2D linear grayscale float32 array.

    Parameters
    ----------
    image_path : str or Path
        Path to the image file.
    image_format : str or None
        Explicit format selector: "arw" (or "raw"), "jpg" (or "jpeg"), "tif" (or "tiff"),
        or None / "auto" to detect from the file extension.
    jpg_gamma : float
        Approximate inverse-gamma applied only when loading JPG files.
    """
    fmt = (
        Path(image_path).suffix.lstrip(".").lower()
        if image_format is None or str(image_format).lower() == "auto"
        else str(image_format).lstrip(".").lower()
    )

    if fmt in ("arw", "raw"):
        image = _load_arw(image_path)
    elif fmt in ("jpg", "jpeg"):
        image = _load_jpg(image_path, jpg_gamma=jpg_gamma)
    elif fmt in ("tif", "tiff"):
        image = _load_tiff(image_path)
    else:
        raise ValueError(f"Unsupported image format: {fmt!r} (expected 'arw', 'jpg', or 'tiff')")

    # Convert RGB(A) images to grayscale luminance
    if image.ndim == 3 and image.shape[2] in (3, 4):
        image = (
            0.2126 * image[:, :, 0]
            + 0.7152 * image[:, :, 1]
            + 0.0722 * image[:, :, 2]
        )
    elif image.ndim != 2:
        raise ValueError(f"Unsupported image dimensions: {image.shape}")

    # Returns 2D array with linear brightness values
    return image


# --- Crop image using user-defined ROI ---

def crop_image(image, roi):
# crop ONE image

    # Read rectangle coordinates
    x = roi["x"]
    y = roi["y"]
    width = roi["width"]
    height = roi["height"]

    # Get image dimensions
    image_height, image_width = image.shape

    # Validate ROI
    if (
        x < 0 or y < 0
        or width <= 0 or height <= 0
        or x + width > image_width
        or y + height > image_height
    ):
        raise ValueError(
            f"ROI is outside image boundaries: {roi}"
        )

    # Crop image using NumPy slicing
    cropped = image[
        y:y + height,
        x:x + width
    ]

    return cropped

