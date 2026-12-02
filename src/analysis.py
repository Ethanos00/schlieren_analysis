import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter

from utils import masked_gaussian_filter


def derive_gradient(
    heated: np.ndarray,           # [2D float array, (H, W)] Grayscale image (0.0 to 1.0) with heat source ON
    reference: np.ndarray,        # [2D float array, (H, W)] Baseline grayscale image (0.0 to 1.0) with heat source OFF
    slope: np.ndarray,            # [2D float array, (H, W)] Pixelwise calibration slope: dI / ds_blade (intensity / mm)
    f_eff_m: float,               # [scalar, meters] Effective focal length of the schlieren mirror/lens before the knife edge
    optical_depth_m: float,       # [scalar, meters] Length (L) of the heat plate along the optical beam axis
    n_ambient: float,             # [scalar, dimensionless] Refractive index (n_0) of undisturbed room air (~1.00027)
    smooth_sigma_px: float,       # [scalar, pixels] Gaussian blur radius to reduce pixel noise before integrating (0 = off)
    valid_mask: np.ndarray | None = None,  # [2D bool array, (H, W)] Valid circular mirror mask from calibration
    angle_sign: int = 1,          # [+1 or -1] Sign convention accounting for knife-edge and image inversion orientation
    min_abs_slope_per_mm: float = 1e-4,    # Reject near-zero calibration slopes that blow up delta_I / slope
    remove_ambient_offset: bool = False,   # Legacy flag: if True and detrend_mode is None, uses "global"
    ambient_detrend_mode: str | None = None,  # "none", "global", or "horizontal"
    ambient_baseline_rows_fraction: tuple[float, float] = (0.55, 0.95),
    ambient_anchor_row: int | None = None, # If set, ambient baseline zone starts at ambient_anchor_row
    ambient_detrend_sigma_px: float = 250.0,
) -> tuple[
    np.ndarray,                   # delta_I:      [2D float array, (H, W)] Masked (and optionally blurred) brightness change
    np.ndarray,                   # delta_spot_m: [2D float array, (H, W)] Inferred light-spot shift at knife edge (meters)
    np.ndarray                    # grad:         [2D float array, (H, W)] Vertical refractive index gradient dn/dy_up (1 / meters)
]:
    if angle_sign not in (-1, 1):
        raise ValueError(f"angle_sign must be +1 or -1, got {angle_sign}")

    # Valid pixels inside the circular mirror with well-conditioned calibration slope
    safe_mask = (
        np.isfinite(heated)
        & np.isfinite(reference)
        & np.isfinite(slope)
        & (np.abs(slope) >= min_abs_slope_per_mm)
    )
    if valid_mask is not None:
        safe_mask &= np.asarray(valid_mask, dtype=bool)

    # Raw brightness difference inside valid mirror mask
    delta_I = np.where(safe_mask, heated.astype(np.float64) - reference.astype(np.float64), np.nan)

    # Determine ambient baseline detrending mode
    if ambient_detrend_mode is None:
        mode = "global" if remove_ambient_offset else "none"
    else:
        mode = str(ambient_detrend_mode).lower()

    if mode in ("global", "horizontal"):
        H, W = delta_I.shape
        r_lo = (
            int(np.clip(ambient_anchor_row, 0, H))
            if ambient_anchor_row is not None
            else int(np.clip(ambient_baseline_rows_fraction[0] * H, 0, H))
        )
        r_hi = int(np.clip(ambient_baseline_rows_fraction[1] * H, r_lo, H))
        amb_mask = safe_mask.copy()
        amb_mask[:r_lo, :] = False
        amb_mask[r_hi:, :] = False

        if amb_mask.any():
            amb_vals = delta_I[amb_mask]
            amb_vals = amb_vals[np.isfinite(amb_vals)]
            p02, p98 = np.percentile(amb_vals, [2, 98])
            trimmed = amb_vals[(amb_vals >= p02) & (amb_vals <= p98)]
            global_mean = float(np.mean(trimmed)) if trimmed.size else float(np.mean(amb_vals))

            if mode == "global":
                delta_I = np.where(safe_mask, delta_I - global_mean, np.nan)
            else:
                # Smooth 1D horizontal baseline b(x) from the undisturbed lower ambient region (no y-extrapolation)
                col_b = np.full(W, global_mean, dtype=np.float64)
                col_w = np.zeros(W, dtype=np.float64)
                for c in range(W):
                    v = delta_I[amb_mask[:, c], c]
                    v = v[np.isfinite(v)]
                    if v.size >= 80:
                        lo, hi = np.percentile(v, [2, 98])
                        tv = v[(v >= lo) & (v <= hi)]
                        col_b[c] = float(np.mean(tv)) if tv.size else global_mean
                        col_w[c] = 1.0
                w_sm = gaussian_filter(col_w, sigma=ambient_detrend_sigma_px)
                b_sm = np.where(
                    w_sm > 1e-6,
                    gaussian_filter(col_b * col_w, sigma=ambient_detrend_sigma_px) / np.maximum(w_sm, 1e-9),
                    global_mean,
                )
                delta_I = np.where(safe_mask, delta_I - b_sm[None, :], np.nan)

    # Mask-aware Gaussian smoothing of delta_I BEFORE dividing by slope so background never bleeds in
    if smooth_sigma_px > 0:
        delta_I = masked_gaussian_filter(delta_I, safe_mask, smooth_sigma_px).astype(np.float64)

    # Light-spot displacement at the knife edge (1e-3 converts mm from calibration slope into meters)
    delta_spot_m = np.full_like(delta_I, np.nan, dtype=np.float64)
    delta_spot_m[safe_mask] = 1e-3 * (-delta_I[safe_mask] / slope[safe_mask])

    # Small-angle deflection: theta = angle_sign * delta_spot / f_eff
    theta = angle_sign * delta_spot_m / f_eff_m

    # Path-averaged vertical refractive index gradient: dn/dy_up = n_0 * theta / L
    grad = n_ambient * theta / optical_depth_m

    return delta_I, delta_spot_m, grad


def integrate_from_bottom(
    dn_dy: np.ndarray,        # [2D float array, (H, W)] Vertical gradient dn/dy_up from Step 1 (1 / meters)
    meters_per_pixel: float,  # [scalar, meters/px] Physical height of 1 pixel at the test section
    n_ambient: float,         # [scalar, dimensionless] Refractive index of undisturbed room air (~1.00027)
    ref_bottom_rows: int = 20,
    ambient_anchor_row: int | None = None,  # Optional higher anchor row (rows >= anchor_row held at n_ambient)
) -> np.ndarray:              # returns n_out: [2D float array, (H, W)] Refractive index field
    """Integrate dn/dy upward column-by-column from an ambient anchor row toward the top."""
    H, W = dn_dy.shape
    anchor_row = int(ambient_anchor_row) if ambient_anchor_row is not None else (H - ref_bottom_rows)
    if not (1 <= anchor_row < H):
        raise ValueError(f"anchor_row ({anchor_row}) must be in [1, {H - 1}]")

    g_clean = np.nan_to_num(dn_dy, nan=0.0)

    n_out = np.full((H, W), np.nan, dtype=np.float64)
    n_out[anchor_row:] = n_ambient

    # March upward row-by-row (decreasing row index = bottom to top in the flipped image)
    for row in range(anchor_row - 1, -1, -1):
        a = g_clean[row + 1]
        b = g_clean[row]
        n_out[row] = n_out[row + 1] + 0.5 * (a + b) * meters_per_pixel

    # Mask out pixels outside the valid region after integrating
    n_out[~np.isfinite(dn_dy)] = np.nan
    return n_out


def integrate_poisson_from_anchor(
    dn_dy: np.ndarray,        # [2D float array, (H, W)] Vertical gradient dn/dy_up (1 / meters)
    meters_per_pixel: float,  # [scalar, meters/px] Physical height of 1 pixel at the test section
    n_ambient: float,         # [scalar, dimensionless] Refractive index of undisturbed room air (~1.00027)
    ambient_anchor_row: int,  # Row below which air is assumed undisturbed ambient (u = n - n_0 = 0)
    lam: float = 1.0,         # Horizontal coupling regularization weight (0 = exact 1D column integration)
    downsample: int = 4,      # Grid downsampling factor for fast sparse linear solve
) -> np.ndarray:              # returns n_out: [2D float array, (H, W)] Refractive index field
    """2D regularized Poisson integration from `ambient_anchor_row` upward to the top.

    Minimizes:
        sum_vert  (u[r, c] - u[r+1, c] - h * g_mid)^2
      + lam * sum_horiz (u[r, c+1] - u[r, c])^2
    subject to Dirichlet boundary u = 0 (n = n_ambient) for r >= ambient_anchor_row.
    """
    H, W = dn_dy.shape
    if not (1 <= ambient_anchor_row < H):
        raise ValueError(f"ambient_anchor_row ({ambient_anchor_row}) must be in [1, {H - 1}]")

    valid_full = np.isfinite(dn_dy)
    ds = max(1, int(downsample))
    g = np.nan_to_num(dn_dy[::ds, ::ds], nan=0.0)
    m = valid_full[::ds, ::ds].copy()
    h_step = meters_per_pixel * ds
    ar = min(max(1, ambient_anchor_row // ds), g.shape[0] - 1)
    Hs, Ws = g.shape

    active = m.copy()
    active[ar:, :] = False
    ys, xs = np.where(active)
    N = len(ys)
    if N == 0:
        return np.where(valid_full, n_ambient, np.nan)

    idx_map = np.full((Hs, Ws), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(N, dtype=np.int32)

    rows_l, cols_l, vals_l = [], [], []
    rhs = np.zeros(N, dtype=np.float64)

    # 1. Vertical gradient fidelity terms between (r, c) and (r+1, c)
    u_idx = idx_map[:-1, :]
    d_idx = idx_map[1:, :]
    g_mid = 0.5 * (g[:-1, :] + g[1:, :])

    # Both pixels active
    both_v = (u_idx >= 0) & (d_idx >= 0)
    iu = u_idx[both_v]
    id_ = d_idx[both_v]
    gm = h_step * g_mid[both_v]
    ones = np.ones_like(gm)
    rows_l.extend([iu, id_, iu, id_])
    cols_l.extend([iu, id_, id_, iu])
    vals_l.extend([ones, ones, -ones, -ones])
    np.add.at(rhs, iu, gm)
    np.add.at(rhs, id_, -gm)

    # Lower pixel is Dirichlet ambient boundary (u = 0)
    dir_v = (u_idx >= 0) & (d_idx < 0)
    iu_d = u_idx[dir_v]
    gm_d = h_step * g_mid[dir_v]
    rows_l.append(iu_d)
    cols_l.append(iu_d)
    vals_l.append(np.ones_like(gm_d))
    np.add.at(rhs, iu_d, gm_d)

    # 2. Horizontal coupling terms between (r, c) and (r, c+1)
    if lam > 0:
        l_idx = idx_map[:, :-1]
        r_idx = idx_map[:, 1:]
        both_h = (l_idx >= 0) & (r_idx >= 0)
        il = l_idx[both_h]
        ir = r_idx[both_h]
        w_h = np.full(len(il), float(lam), dtype=np.float64)
        rows_l.extend([il, ir, il, ir])
        cols_l.extend([il, ir, ir, il])
        vals_l.extend([w_h, w_h, -w_h, -w_h])

    A = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(N, N),
    ).tocsc()
    u_vec = spla.spsolve(A, rhs)

    dn_ds = np.zeros((Hs, Ws), dtype=np.float64)
    dn_ds[ys, xs] = u_vec

    # Upsample smoothly back to full ROI resolution if downsampled
    if ds > 1:
        # Masked upsampling via normalized resize so zeros outside mask don't bleed into the mirror rim
        m_f = m.astype(np.float32)
        num_full = cv2.resize((dn_ds * m_f).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        den_full = cv2.resize(m_f, (W, H), interpolation=cv2.INTER_LINEAR)
        dn_full = np.where(den_full > 1e-6, num_full / np.maximum(den_full, 1e-9), 0.0).astype(np.float64)
    else:
        dn_full = dn_ds

    n_out = np.where(valid_full, n_ambient + dn_full, np.nan)
    return n_out


def index_to_temperature(
    n: np.ndarray,           # [2D float array, (H, W)] Reconstructed refractive index from Step 2
    pressure_pa: float,      # [scalar, Pascals] Room atmospheric pressure (~101325.0 Pa at sea level)
    K_m3_kg: float,          # [scalar, m^3/kg] Gladstone-Dale constant for air (~2.25e-4)
    R_j_kgK: float           # [scalar, J/(kg*K)] Specific gas constant for dry air (~287.05)
) -> np.ndarray:             # returns T_celsius: [2D float array, (H, W)] Air temperature in Celsius
    # Gladstone-Dale: n - 1 = K * rho  =>  rho = (n - 1) / K
    # Ideal gas law:  T = P / (rho * R) = (K * P) / (R * (n - 1))
    denom = R_j_kgK * (n - 1.0)

    T_kelvin = np.divide(
        K_m3_kg * pressure_pa,
        denom,
        out=np.full_like(n, np.nan, dtype=np.float64),
        where=np.isfinite(denom) & (denom > 0),
    )

    return T_kelvin - 273.15
