from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from analysis import (
    derive_gradient,
    index_to_temperature,
    integrate_from_bottom,
    integrate_poisson_from_anchor,
)
from utils import crop_image, load_config, load_image, resolve_path


def _plot_grid(results, panels, n_ambient, phys, valid_pixels, out_path, suptitle, row_slice=None):
    fig, axes = plt.subplots(
        len(results), len(panels),
        figsize=(18, max(3.6, 3.2 * len(results))),
        squeeze=False,
        constrained_layout=True,
    )

    for i, (cond, heated, dI, g, n_field, T_celsius, grad_T) in enumerate(results):
        heated_disp = np.where(valid_pixels, heated, np.nan)
        values = [None, heated_disp, dI, g, n_field - n_ambient, T_celsius, grad_T]
        for j, (idx, title, cmap) in enumerate(panels):
            ax = axes[i, j]
            data = values[idx]
            if row_slice is not None:
                data = data[row_slice, :]
            finite = data[np.isfinite(data)]
            if idx in (2, 3, 4, 6):
                lim = float(np.nanpercentile(np.abs(finite), 98)) if finite.size else 1.0
                lim = max(lim, 1e-15)
                im = ax.imshow(data, cmap=cmap, vmin=-lim, vmax=lim)
            elif idx == 5:
                if finite.size:
                    lo, hi = np.nanpercentile(finite, [2, 98])
                    lo = min(lo, float(phys["ambient_temp_C"]) - 5.0)
                    hi = max(hi, float(phys["ambient_temp_C"]) + 5.0)
                else:
                    lo, hi = 0.0, 100.0
                im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi)
            else:
                if finite.size:
                    lo, hi = np.nanpercentile(finite, [1, 99])
                    hi = max(hi, lo + 1e-6)
                else:
                    lo, hi = 0.0, 1.0
                im = ax.imshow(data, cmap="gray", vmin=lo, vmax=hi)

            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=11)
            if j == 0:
                ax.set_ylabel(cond["label"], fontsize=11)
            if j > 0:
                fig.colorbar(im, ax=ax, fraction=0.045, pad=0.015)

    fig.suptitle(suptitle, fontsize=14)
    fig.savefig(out_path, dpi=170)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quantitative schlieren analysis")
    default_cfg = Path(__file__).resolve().parent / "config.yaml"
    parser.add_argument("config", nargs="?", default=str(default_cfg), help="Path to config.yaml")
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening GUI windows")
    parser.add_argument("--out-dir", default=None, help="Optional output directory override (default: output/analysis)")
    parser.add_argument("--labels", nargs="+", default=None, help="Optional list of condition labels to run")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config_dir = config_path.parent

    # 1. Load config.yaml via shared utils
    config = load_config(config_path)
    cal_cfg = config["calibration"]
    roi = cal_cfg["roi"]
    img_cfg = config.get("images", {})
    image_format = img_cfg.get("format", "auto")
    jpg_gamma = float(img_cfg.get("jpg_gamma", 2.2))
    phys = config["physics"]
    geo = config["geometry"]

    # 2. Set up input/output paths
    project_dir = Path(__file__).resolve().parent.parent
    output_root = project_dir / config.get("output_dir", "output")
    cal_path = output_root / "calibration" / "calibration.npz"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (output_root / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Load calibration data saved by calibration.py
    cal = np.load(cal_path)
    ref_pos_mm = float(cal["reference_position_mm"])
    slope = cal["slope"]                  # brightness / mm
    positions_mm = cal["positions_mm"]    # calibrated blade positions in mm
    valid_pixels = (
        cal["valid_pixels"].astype(bool)
        if "valid_pixels" in cal
        else np.isfinite(slope)
    )
    print(f"Loaded calibration: {cal_path}")
    print(f"Valid mirror mask: {100.0 * valid_pixels.mean():.2f}% of ROI")

    # Load dedicated heater-OFF reference image(s) from config.yaml (averaging if a list is provided)
    ref_cfg = config.get("images", {}).get("reference")
    if ref_cfg:
        ref_list = ref_cfg if isinstance(ref_cfg, list) else [ref_cfg]
        ref_stack = []
        for r_item in ref_list:
            ref_path = resolve_path(r_item, config_dir)
            ref_full = load_image(ref_path, image_format=image_format, jpg_gamma=jpg_gamma)
            ref_stack.append(crop_image(ref_full, roi))
        reference = np.mean(np.stack(ref_stack, axis=0), axis=0).astype(np.float32)
        print(f"Averaged {len(ref_stack)} reference image(s): {[Path(r).name for r in ref_list]}")
    else:
        reference = cal["reference_image"]

    # Optionally mask out opaque object shadow (e.g. solid hot plate at top of reference image)
    min_ref_intensity = float(geo.get("min_reference_intensity", 0.0))
    if min_ref_intensity > 0:
        ref_smooth = gaussian_filter(reference.astype(np.float32), sigma=8.0)
        air_mask = valid_pixels & (ref_smooth >= min_ref_intensity)
        print(
            f"Masked opaque shadow (ref < {min_ref_intensity}): "
            f"{100.0 * air_mask.mean():.2f}% of ROI remaining"
        )
    else:
        air_mask = valid_pixels

    # 4. Compute ambient refractive index n_0 from room temperature and pressure
    n_ambient = 1.0 + (
        phys["K_m3_per_kg"] * phys["pressure_pa"]
        / (phys["R_air_j_per_kgK"] * (phys["ambient_temp_C"] + 273.15))
    )
    print(f"Ambient refractive index n_0 = {n_ambient:.9f}")

    H = reference.shape[0]
    ref_bottom_rows = int(geo.get("ref_bottom_rows", geo.get("ref_top_rows", 20)))
    ambient_anchor_row = (
        int(geo["ambient_anchor_row"])
        if geo.get("ambient_anchor_row") is not None
        else (H - ref_bottom_rows)
    )
    integration_method = str(geo.get("integration_method", "1d")).lower()
    poisson_lambda = float(geo.get("poisson_lambda", 1.0))
    poisson_downsample = int(geo.get("poisson_downsample", 4))
    angle_sign = int(geo.get("angle_sign", 1))
    min_abs_slope = float(cal_cfg.get("min_abs_slope_per_mm", 1e-4))
    remove_ambient_offset = bool(geo.get("remove_ambient_offset", False))
    ambient_detrend_mode = geo.get("ambient_detrend_mode")
    amb_rows_frac = tuple(geo.get("ambient_baseline_rows_fraction", (0.55, 0.95)))
    ambient_detrend_sigma = float(geo.get("ambient_detrend_sigma_px", 250.0))

    print(
        f"Integration: method={integration_method}, anchor_row={ambient_anchor_row}/{H}"
        + (f", lambda={poisson_lambda:g}, downsample={poisson_downsample}" if integration_method == "poisson" else "")
    )

    conditions = config["images"]["heated"]
    if args.labels:
        allowed = set(args.labels)
        conditions = [c for c in conditions if c["label"] in allowed]
    if not conditions:
        raise ValueError("No matching heated/cold conditions found in config.yaml.")

    results = []
    summary = []

    # 5. Run analysis on each heated image
    for cond in conditions:
        label = cond["label"]
        heated_path = resolve_path(cond["file"], config_dir)
        heated_full = load_image(heated_path, image_format=image_format, jpg_gamma=jpg_gamma)
        heated = crop_image(heated_full, roi)

        if heated.shape != reference.shape:
            raise ValueError(
                f"Shape mismatch for '{label}': heated {heated.shape} vs reference {reference.shape}"
            )

        # Step 1: Brightness change -> light-spot shift (m) -> dn/dy_up (1/m)
        delta_I, delta_spot_m, dn_dy = derive_gradient(
            heated=heated,
            reference=reference,
            slope=slope,
            f_eff_m=float(geo["f_eff_m"]),
            optical_depth_m=float(geo["optical_depth_m"]),
            n_ambient=n_ambient,
            smooth_sigma_px=float(geo.get("smooth_sigma_px", 0.0)),
            valid_mask=air_mask,
            angle_sign=angle_sign,
            min_abs_slope_per_mm=min_abs_slope,
            remove_ambient_offset=remove_ambient_offset,
            ambient_detrend_mode=ambient_detrend_mode,
            ambient_baseline_rows_fraction=amb_rows_frac,
            ambient_anchor_row=ambient_anchor_row if geo.get("ambient_anchor_row") is not None else None,
            ambient_detrend_sigma_px=ambient_detrend_sigma,
        )

        # Reject extrapolation beyond the measured knife-edge calibration sweep (mm)
        s_equiv_mm = ref_pos_mm - (delta_spot_m * 1e3)
        inside = (s_equiv_mm >= positions_mm.min()) & (s_equiv_mm <= positions_mm.max())
        dn_dy[~inside] = np.nan

        # Step 2: Integrate upward from ambient anchor row -> refractive index n(x, y)
        if integration_method == "poisson":
            n_field = integrate_poisson_from_anchor(
                dn_dy=dn_dy,
                meters_per_pixel=float(geo["meters_per_pixel"]),
                n_ambient=n_ambient,
                ambient_anchor_row=ambient_anchor_row,
                lam=poisson_lambda,
                downsample=poisson_downsample,
            )
        else:
            n_field = integrate_from_bottom(
                dn_dy=dn_dy,
                meters_per_pixel=float(geo["meters_per_pixel"]),
                n_ambient=n_ambient,
                ref_bottom_rows=ref_bottom_rows,
                ambient_anchor_row=ambient_anchor_row,
            )

        # Step 3: Refractive index -> air temperature T(x, y) in Celsius
        T_celsius = index_to_temperature(
            n=n_field,
            pressure_pa=float(phys["pressure_pa"]),
            K_m3_kg=float(phys["K_m3_per_kg"]),
            R_j_kgK=float(phys["R_air_j_per_kgK"]),
        )

        # Optional: mask unphysical temperature outliers
        if phys.get("plausible_temp_C"):
            lo, hi = phys["plausible_temp_C"]
            T_celsius[(T_celsius < lo) | (T_celsius > hi)] = np.nan

        # Direct vertical temperature gradient dT/dy via chain rule
        grad_T = -(float(phys["K_m3_per_kg"]) * float(phys["pressure_pa"])) / (
            float(phys["R_air_j_per_kgK"]) * (n_field - 1.0) ** 2
        ) * dn_dy
        grad_T[~np.isfinite(T_celsius)] = np.nan

        results.append((cond, heated, delta_I, dn_dy, n_field, T_celsius, grad_T))

        # Save all 2D field arrays for this condition
        np.savez_compressed(
            out_dir / f"{label}_fields.npz",
            brightness=heated,
            brightness_change=delta_I,
            dn_dy_per_m=dn_dy,
            n=n_field,
            temperature_C=T_celsius,
            dT_dy_K_per_m=grad_T,
            valid_pixels=air_mask,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # Compute temperature stats in the active integrated region (above ambient_anchor_row)
            T_active = T_celsius[:ambient_anchor_row, :]
            finite_T = T_active[np.isfinite(T_active)]
            p01_T = f"{np.nanpercentile(finite_T, 1):.2f}" if finite_T.size else ""
            p05_T = f"{np.nanpercentile(finite_T, 5):.2f}" if finite_T.size else ""
            median_T = f"{np.nanmedian(finite_T):.2f}" if finite_T.size else ""
            p90_T = f"{np.nanpercentile(finite_T, 90):.2f}" if finite_T.size else ""
            p95_T = f"{np.nanpercentile(finite_T, 95):.2f}" if finite_T.size else ""
            p99_T = f"{np.nanpercentile(finite_T, 99):.2f}" if finite_T.size else ""
            valid_grad_frac = float(np.mean(np.isfinite(dn_dy)))
            valid_in_mirror = float(np.mean(np.isfinite(dn_dy[air_mask]))) if air_mask.any() else 0.0
            print(
                f"[{label}] valid_grad={100*valid_grad_frac:.1f}% of ROI "
                f"({100*valid_in_mirror:.1f}% of air mask) | "
                f"Active-zone T p01={p01_T} C, p05={p05_T} C, med={median_T} C, "
                f"p90={p90_T} C, p95={p95_T} C, p99={p99_T} C"
            )
            summary.append({
                "label": label,
                "heater_reference_C": cond.get("heater_reference_C", ""),
                "valid_gradient_fraction": f"{valid_grad_frac:.3f}",
                "valid_in_mirror_fraction": f"{valid_in_mirror:.3f}",
                "p01_reconstructed_air_C": p01_T,
                "p05_reconstructed_air_C": p05_T,
                "median_reconstructed_air_C": median_T,
                "p90_reconstructed_air_C": p90_T,
                "p95_reconstructed_air_C": p95_T,
                "p99_reconstructed_air_C": p99_T,
            })

    # 6. Write summary CSV
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    # 7. Plot full comparison grid and zoomed hot-plate region
    panels = [
        (1, "Heated image", None),
        (2, "Δ brightness", "coolwarm"),
        (3, "∂n/∂y (m⁻¹)", "coolwarm"),
        (4, "n − n₀", "coolwarm"),
        (5, "Air temperature (°C)", "inferno"),
        (6, "∂T/∂y (K/m)", "coolwarm"),
    ]
    grid_path = out_dir / "comparison_grid.png"
    fig_full = _plot_grid(
        results, panels, n_ambient, phys, air_mask, grid_path,
        f"Knife-edge schlieren ({integration_method}, anchor_row={ambient_anchor_row})",
    )
    print(f"Wrote {grid_path}")

    figs = [fig_full]
    if ambient_anchor_row < H - 200:
        zoom_end = min(H, ambient_anchor_row + 100)
        zoom_path = out_dir / "hotplate_zoom.png"
        fig_zoom = _plot_grid(
            results, panels, n_ambient, phys, air_mask, zoom_path,
            f"Zoomed active region (rows 0–{zoom_end}, {integration_method}, λ={poisson_lambda:g})",
            row_slice=slice(0, zoom_end),
        )
        figs.append(fig_zoom)
        print(f"Wrote {zoom_path}")

    if not args.no_show:
        plt.show()
    else:
        for fig in figs:
            plt.close(fig)

    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
