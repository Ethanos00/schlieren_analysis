# ==========================================
# KNIFE-EDGE SCHLIEREN CALIBRATION
# ==========================================
# Fits pixelwise brightness-vs-knife-edge slope inside the circular schlieren mirror,
# optionally applies mask-aware Gaussian blurring to suppress camera sensor noise,
# and exports output/calibration/calibration.npz for analysis.

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    label as nd_label,
)

from utils import (
    crop_image,
    load_config,
    load_image,
    masked_gaussian_filter,
    resolve_path,
)


# --- Load all calibration images ---

def load_calibration_images(config: dict, config_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    frames = config["calibration"]["frames"]
    roi = config["calibration"]["roi"]
    img_cfg = config.get("images", {})
    image_format = img_cfg.get("format", "auto")
    jpg_gamma = float(img_cfg.get("jpg_gamma", 2.2))

    positions = []
    images = []

    for frame in frames:
        if "blade_mm" in frame:
            blade_mm = float(frame["blade_mm"])
        elif "blade_um" in frame:
            blade_mm = float(frame["blade_um"]) * 1e-3
        else:
            raise KeyError("Each calibration frame must specify 'blade_mm' or 'blade_um'.")

        image_path = resolve_path(frame["file"], config_dir)
        image = load_image(image_path, image_format=image_format, jpg_gamma=jpg_gamma)
        cropped = crop_image(image, roi)

        positions.append(blade_mm)
        images.append(cropped)
        print(f"Loaded: {image_path.name} | Blade: {blade_mm:.3f} mm")

    positions_arr = np.array(positions, dtype=np.float64)
    images_arr = np.stack(images, axis=0)

    order = np.argsort(positions_arr)
    return positions_arr[order], images_arr[order]


# --- Build circular schlieren mirror mask ---

def build_mirror_mask(positions: np.ndarray, images: np.ndarray, cal_cfg: dict) -> np.ndarray:
    """Identify the circular schlieren mirror and invalidate dark border pixels.

    Uses the difference between the lowest-blade-position frames and highest-blade-position
    frames (averaged per extreme position) so per-frame sensor noise does not inflate the
    background span even when many repeat calibration frames are loaded.
    """
    min_span = float(cal_cfg.get("minimum_intensity_span", 0.005))
    span_frac = float(cal_cfg.get("mask_span_fraction", 0.35))
    erosion_px = int(cal_cfg.get("mask_erosion_px", 20))
    detect_sigma = float(cal_cfg.get("mask_detect_sigma_px", 12.0))

    lo_img = images[np.isclose(positions, positions.min())].mean(axis=0)
    hi_img = images[np.isclose(positions, positions.max())].mean(axis=0)
    # Smooth signed difference BEFORE abs() so zero-mean corner noise cancels out cleanly
    span_smooth = np.abs(gaussian_filter((lo_img - hi_img).astype(np.float32), sigma=detect_sigma))

    p98 = float(np.percentile(span_smooth, 98))
    threshold = max(min_span, span_frac * p98)
    mask = span_smooth >= threshold

    # Keep only the largest connected region (the circular mirror) and fill interior holes
    labeled, num_features = nd_label(mask)
    if num_features > 0:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        mask = labeled == sizes.argmax()
    mask = binary_fill_holes(mask)

    # Erode slightly so defocused/vignetted mirror rim pixels are excluded
    if erosion_px > 0 and mask.any():
        eroded = binary_erosion(mask, iterations=erosion_px)
        if eroded.any():
            mask = eroded

    return mask


# --- Fit knife-edge calibration for every pixel ---

def fit_pixel_calibration(
    positions: np.ndarray,
    images: np.ndarray,
    mirror_mask: np.ndarray,
    smooth_sigma_px: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit I(s) = slope * s + intercept per pixel inside `mirror_mask`."""
    if smooth_sigma_px > 0:
        fit_images = np.stack(
            [masked_gaussian_filter(img, mirror_mask, smooth_sigma_px) for img in images],
            axis=0,
        )
    else:
        fit_images = np.where(mirror_mask[None, :, :], images, np.nan)

    x = positions - positions.mean()
    denominator = float(np.sum(x ** 2))
    if denominator == 0:
        raise ValueError("Calibration requires at least two distinct blade positions.")

    clean_images = np.nan_to_num(fit_images, nan=0.0)
    mean_image = np.mean(clean_images, axis=0)

    slope = np.tensordot(x, clean_images, axes=(0, 0)) / denominator
    intercept = mean_image - slope * positions.mean()

    slope = np.where(mirror_mask, slope, np.nan)
    intercept = np.where(mirror_mask, intercept, np.nan)

    predicted = positions[:, None, None] * slope[None, :, :] + intercept[None, :, :]
    residuals = fit_images - predicted
    rmse = np.sqrt(np.mean(residuals ** 2, axis=0))
    intensity_span = np.max(fit_images, axis=0) - np.min(fit_images, axis=0)
    relative_error = rmse / np.maximum(intensity_span, 1e-10)

    return slope, intercept, rmse, intensity_span, relative_error, fit_images


# --- Final valid pixel mask ---

def find_valid_pixels(
    mirror_mask: np.ndarray,
    slope: np.ndarray,
    intensity_span: np.ndarray,
    relative_error: np.ndarray,
    cal_cfg: dict,
) -> np.ndarray:
    min_span = float(cal_cfg.get("minimum_intensity_span", 0.005))
    min_abs_slope = float(cal_cfg.get("min_abs_slope_per_mm", 1e-3))

    valid = (
        mirror_mask
        & np.isfinite(slope)
        & (np.abs(slope) >= min_abs_slope)
        & np.isfinite(intensity_span)
        & (intensity_span >= min_span)
    )

    if cal_cfg.get("max_relative_fit_error") is not None:
        max_error = float(cal_cfg["max_relative_fit_error"])
        valid &= np.isfinite(relative_error) & (relative_error <= max_error)

    print(f"Mirror mask pixels: {100.0 * mirror_mask.mean():.2f}% of ROI")
    print(f"Usable calibration pixels: {100.0 * valid.mean():.2f}% of ROI")
    return valid


# --- Diagnostic plots ---

def save_calibration_plots(
    positions: np.ndarray,
    images: np.ndarray,
    valid: np.ndarray,
    slope: np.ndarray,
    relative_error: np.ndarray,
    output_dir: Path,
    show: bool = True,
) -> None:
    # 1. Average calibration curve inside the valid mirror mask
    mean_brightness = np.array([img[valid].mean() for img in images], dtype=np.float64)
    avg_slope, avg_intercept = np.polyfit(positions, mean_brightness, 1)
    fitted = avg_slope * positions + avg_intercept
    ss_res = np.sum((mean_brightness - fitted) ** 2)
    ss_tot = np.sum((mean_brightness - mean_brightness.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    fig1, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.scatter(positions, mean_brightness, color="tab:blue", zorder=3, label="Mirror mean brightness")
    xs = np.linspace(positions.min(), positions.max(), 200)
    ax1.plot(
        xs,
        avg_slope * xs + avg_intercept,
        color="tab:red",
        label=f"Linear fit: {avg_slope:.5f}/mm (R² = {r2:.4f})",
    )
    ax1.set_xlabel("Knife-edge position (mm)")
    ax1.set_ylabel("Mean linear brightness (inside mirror)")
    ax1.set_title("Knife-Edge Calibration Curve")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(output_dir / "calibration_curve.png", dpi=150)

    # 2. Valid mask, calibration slope map, and relative error map
    fig2, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

    axes[0].imshow(valid.astype(np.float32), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Valid Mirror Mask ({100.0 * valid.mean():.1f}%)")
    axes[0].axis("off")

    slope_plot = np.where(valid, slope, np.nan)
    finite_s = slope_plot[np.isfinite(slope_plot)]
    s_lo, s_hi = np.percentile(finite_s, [2, 98]) if finite_s.size else (-1.0, 1.0)
    im1 = axes[1].imshow(slope_plot, cmap="viridis", vmin=s_lo, vmax=s_hi)
    axes[1].set_title("Calibration Slope (brightness / mm)")
    axes[1].axis("off")
    fig2.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    err_plot = np.where(valid, relative_error, np.nan)
    finite_e = err_plot[np.isfinite(err_plot)]
    e_hi = float(np.percentile(finite_e, 98)) if finite_e.size else 0.2
    im2 = axes[2].imshow(err_plot, cmap="magma", vmin=0, vmax=max(e_hi, 0.05))
    axes[2].set_title("Relative Linear Fit Error")
    axes[2].axis("off")
    fig2.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)

    fig2.savefig(output_dir / "calibration_maps.png", dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)


# --- Main program ---

def main() -> None:
    parser = argparse.ArgumentParser(description="Run knife-edge schlieren calibration")
    default_cfg = Path(__file__).resolve().parent / "config.yaml"
    parser.add_argument("config", nargs="?", default=str(default_cfg), help="Path to config.yaml")
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening GUI windows")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config_dir = config_path.parent
    project_dir = Path(__file__).resolve().parent.parent

    print("Starting knife-edge calibration...")
    config = load_config(config_path)
    cal_cfg = config["calibration"]

    positions, images = load_calibration_images(config, config_dir)
    print(f"\nLoaded {len(positions)} calibration images, cropped shape = {images.shape[1:]}")

    # 1. Build circular mirror mask (excludes dark rectangular corners outside the mirror)
    mirror_mask = build_mirror_mask(positions, images, cal_cfg)

    for position, img in zip(positions, images):
        print(f"Blade {position:8.3f} mm | Mirror mean brightness: {img[mirror_mask].mean():.6f}")

    # 2. Pixelwise calibration with mask-aware Gaussian blur
    cal_smooth_sigma = float(cal_cfg.get("smooth_sigma_px", 0.0))
    print(f"\nFitting pixelwise calibration (cal smooth_sigma_px = {cal_smooth_sigma:.1f})...")
    slope_map, intercept_map, rmse, span, relative_error, _ = fit_pixel_calibration(
        positions=positions,
        images=images,
        mirror_mask=mirror_mask,
        smooth_sigma_px=cal_smooth_sigma,
    )

    valid = find_valid_pixels(mirror_mask, slope_map, span, relative_error, cal_cfg)
    print(
        f"Slope inside valid mask: median={np.nanmedian(slope_map[valid]):.5f} /mm, "
        f"p05={np.nanpercentile(slope_map[valid], 5):.5f}, "
        f"p95={np.nanpercentile(slope_map[valid], 95):.5f}"
    )
    print(
        f"Relative fit error inside valid mask: median={np.nanmedian(relative_error[valid]):.4f}, "
        f"p95={np.nanpercentile(relative_error[valid], 95):.4f}"
    )

    # 3. Select reference frame (prefer explicit reference_blade_mm if configured)
    if cal_cfg.get("reference_blade_mm") is not None:
        target_mm = float(cal_cfg["reference_blade_mm"])
        reference_index = int(np.argmin(np.abs(positions - target_mm)))
    elif cal_cfg.get("reference_blade_um") is not None:
        target_mm = float(cal_cfg["reference_blade_um"]) * 1e-3
        reference_index = int(np.argmin(np.abs(positions - target_mm)))
    else:
        mirror_means = np.array([img[valid].mean() for img in images])
        midpoint = 0.5 * (mirror_means.min() + mirror_means.max())
        reference_index = int(np.argmin(np.abs(mirror_means - midpoint)))

    reference_image = images[reference_index].copy()
    reference_position_mm = float(positions[reference_index])
    print(f"\nSelected calibration reference blade position: {reference_position_mm:.3f} mm")

    # 4. Save calibration.npz and diagnostic plots
    output_dir = project_dir / config.get("output_dir", "output") / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)

    out_npz = output_dir / "calibration.npz"
    np.savez_compressed(
        out_npz,
        reference_image=reference_image,
        reference_position_mm=reference_position_mm,
        slope=slope_map,
        intercept=intercept_map,
        valid_pixels=valid,
        positions_mm=positions,
        rmse=rmse,
        intensity_span=span,
        relative_error=relative_error,
        cal_smooth_sigma_px=cal_smooth_sigma,
        roi=np.array([cal_cfg["roi"][k] for k in ("x", "y", "width", "height")], dtype=np.int64),
    )

    save_calibration_plots(
        positions=positions,
        images=images,
        valid=valid,
        slope=slope_map,
        relative_error=relative_error,
        output_dir=output_dir,
        show=not args.no_show,
    )

    print(f"\nCalibration saved to: {out_npz}")


if __name__ == "__main__":
    main()
