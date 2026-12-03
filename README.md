# Quantitative Knife-Edge Schlieren Analysis

A Python pipeline for **quantitative knife-edge schlieren imaging** using a single parabolic concave mirror that converts raw camera photographs of refractive-index disturbances (e.g., heated or cooled plates) into 2D fields of:

$$\Delta I(x, y) \quad \longrightarrow \quad \frac{\partial n}{\partial y}(x, y) \quad \longrightarrow \quad n(x, y) - n_0 \quad \longrightarrow \quad T(x, y) \quad (^\circ\text{C})$$

The pipeline supports Sony `.ARW` RAW (16-bit linear), `.TIFF`, and `.JPG` images, automatic circular mirror masking, mask-aware Gaussian smoothing, multi-frame reference averaging, horizontal ambient baseline detrending, and both **1D bottom-to-top** and **2D regularized Poisson** integration.

---

## Repository Structure

```text
schlieren_analysis/
├── README.md
├── .gitignore
├── 3dprints/                  # CAD & STL files for mirror and razor-blade holders
├── images/                    # Ignored by git — experimental datasets across capture days
│   ├── day_2/                 # Early lighter/flame tests (JPG)
│   ├── day_4/                 # Calibration & heated tests (JPG)
│   ├── day_5/                 # Hot plate calibration & heated tests (JPG)
│   └── day_6/                 # Hot & cold plate datasets (ARW & JPG)
│       ├── ARW/{calibration, heated, cold}/
│       └── JPG/{calibration, heated, cold}/
├── output/                    # Ignored by git — generated calibration & analysis outputs
│   ├── calibration/           # calibration.npz, calibration_curve.png, calibration_maps.png
│   └── analysis/              # comparison_grid.png, hotplate_zoom.png, summary.csv, *_fields.npz,
│                              # plus run subfolders (e.g., day6_heated_5321_5326/, day6_cold_5327_5328/, day6_ensemble/)
└── src/
    ├── config.yaml            # All paths, ROI, optical geometry, and solver settings
    ├── utils.py               # Image loading (ARW/JPG/TIFF), cropping, masked Gaussian blur
    ├── calibration.py         # Circular mirror mask + pixelwise knife-edge slope calibration
    ├── analysis.py            # Gradient derivation, detrending, 1D & 2D Poisson integration, T(n)
    └── main.py                # End-to-end analysis runner, CSV summary, and figure generation
```

---

## Experimental Setup Procedures

### 1. Equipment and Materials
- Single front-surface concave parabolic mirror with known focal length
- LED light source with a pinhole or slit (iPhone was used)
- Laser (for alignment)
- Knife edge (razor blade used)
- Caliper or micrometer for displacement measurement
- Camera with manual exposure, focus, and gain settings
- Optical mounts and supporting structure
- Heated or cooled metal plate with adjustable temperature
- Thermocouples or temperature sensors
- Ruler or calibration target (or known mirror diameter) for determining `meters_per_pixel`

### 2. Optical Setup and Alignment
For this single parabolic mirror schlieren system:
- Position the light source and knife-edge/camera assembly along the optical axis so the returning light forms a focused source image right at the knife edge.
- Use a small lateral offset between the source and camera paths.
- Ensure the camera lens is focused sharply on the heated/cooled test region in front of the mirror (not on the knife edge itself).
- Verify that the mirror illuminates evenly across the circular aperture when the knife edge is partially inserted.

### 3. Heater and Test-Region Setup
- Mount a metal plate securely in the optical test region so temperature gradients in the surrounding air are visible within the camera's field of view.
- Attach thermocouples to the object to measure its actual temperature, and position additional temperature sensors in the surrounding air if available.
- Use a controllable heater (or cold plate) to establish each temperature condition.
- Keep the plate and its supports from obstructing unnecessary portions of the optical path.
- Minimize drafts and air movement from ventilation or people walking nearby.
- Measure or establish the optical depth, $D$ (`optical_depth_m`), through the heated region. Ideally, use a geometry where the refractive-index gradient is approximately uniform along the light path; if using open-air heating, note that the effective optical depth is not directly known.

> **Important:** For quantitative reconstruction, a controlled test-region geometry is preferable to an unrestricted thermal plume.

### 4. Knife-Edge Calibration
Perform this procedure with the heater **OFF**:
1. Position the horizontal knife edge so approximately 50% of the focused light is blocked, and define this position as $0\text{ }\mu\text{m}$ (or record the micrometer reading as `reference_blade_mm`).
2. Fix the camera position and settings (manual exposure, focus, ISO, white balance).
3. Move the knife edge vertically using the micrometer translation stage and take calibration photographs at known positions, recording the exact knife-edge position and corresponding filename.
4. Return the knife edge to the reference position.
5. Enter the calibration photographs and micrometer positions into `src/config.yaml` and run `calibration.py` to generate brightness-versus-position curves.
6. Verify that the response is sufficiently sensitive and approximately linear near the reference position.

*Goal: Establish a relationship between pixel brightness and equivalent focal-plane displacement.*

### 5. Optical Geometry Calibration
- **Effective focal length (`f_eff_m`):**
  - Record the calibrated effective focal length (in meters) relating angular deflection in the test section to focal-plane displacement at the knife edge.
- **Meters per pixel (`meters_per_pixel`):**
  - Place a ruler or calibration target in the test-object plane (or use the known physical mirror diameter), take a photograph with the same camera settings and geometry, and compute:
    $$\text{meters per pixel} = \frac{\text{known distance (m)}}{\text{number of pixels}}$$
- **Optical depth ($D$, `optical_depth_m`):**
  - Measure the physical depth of the heated/cooled test region along the direction of light propagation when its boundaries are controlled.
  - If the thermal field varies along the line of sight, a single measured depth is an approximation for path-averaged reconstruction.
- **Deflection sign (`angle_sign`):**
  - Introduce a known vertical optical deflection if possible, confirm whether upward deflection produces positive or negative brightness changes, and set `angle_sign` (`+1` or `-1`) accordingly.

### 6. Reference Image Collection
1. Turn the heater **OFF** and allow the surrounding air to reach ambient conditions.
2. Return the knife edge to its calibrated reference position and keep camera exposure, focus, gain, and lighting fixed.
3. Record the ambient air temperature and atmospheric pressure.
4. Take several reference photographs and average them to reduce random camera noise (either offline as a single image or by listing all reference paths under `images.reference` in `src/config.yaml`).

> **Important:** Do not move the knife edge after taking the reference image(s).

### 7. Heated (or Cold) Image Collection
1. Turn on the heater (or set up the cold plate) at the first desired temperature, allowing the plate and surrounding thermal field to approach a steady condition.
2. Record the actual plate temperature using a thermocouple.
3. Capture several schlieren photographs at that temperature and record the temperature, image filenames, and relevant environmental conditions.
4. Adjust to the next temperature setting and repeat for all desired conditions.

---

## Conceptual & Mathematical Walkthrough

### 1. Image Loading & Linearization (`src/utils.py`)
Quantitative schlieren relies on brightness changes $\Delta I$ being **linearly proportional** to light-spot shifts across the knife edge:

- **Sony `.ARW` RAW (recommended):** Loaded via `rawpy` with `gamma=(1, 1)` (strictly linear sensor response), `no_auto_bright=True` (disables per-frame auto-exposure stretching), `user_wb=[1, 1, 1, 1]` (fixed white balance so frame-to-frame scaling cannot drift), and `output_bps=16` normalized to `[0, 1]`.
- **`.JPG` (fallback):** 8-bit sRGB JPEGs are approximately linearized via $I_{\text{lin}} = (I_{\text{sRGB}} / 255)^{\gamma}$ with `jpg_gamma: 2.2`.
- **Grayscale luminance:** RGB arrays are converted to 2D linear luminance via Rec. 709 weights: $I = 0.2126 R + 0.7152 G + 0.0722 B$.

---

### 2. Circular Mirror Mask & Pixelwise Calibration (`src/calibration.py`)
Before measuring heat, we sweep the knife edge across known micrometer heights $s_k$ (in mm) with the heater **OFF** and the beam unobstructed.

1. **Circular Mirror Mask (`build_mirror_mask`):**  
   The schlieren mirror is a circle inside a rectangular ROI, so the four dark corners have near-zero knife-edge response. Dividing noise by near-zero corner slopes would blow up $\partial n / \partial y$.  
   To isolate the mirror cleanly:
   - Average the frames at the lowest blade position ($I_{\text{lo}}$) and highest blade position ($I_{\text{hi}}$).
   - Smooth the **signed** difference *before* taking the magnitude so zero-mean corner noise cancels out:
     $$S(x, y) = \left| G_{\sigma}(I_{\text{lo}} - I_{\text{hi}}) \right|$$
   - Threshold at $\max(S_{\min}, f_{\text{span}} \cdot P_{98}(S))$ (where $S_{\min}$ is `minimum_intensity_span` and $f_{\text{span}}$ is `mask_span_fraction`), keep the largest connected component, fill interior holes, and erode by `mask_erosion_px` to discard the defocused mirror rim.

2. **Mask-Aware Gaussian Blur (`masked_gaussian_filter`):**  
   High-ISO camera noise causes noisy per-pixel slopes, which amplify error nonlinearly when computing $-\Delta I / m$. Because mirror illumination varies slowly across the beam, each calibration frame is smoothed with normalized convolution strictly inside the mirror mask:
   $$\tilde{I} = \frac{G_{\sigma}(M \cdot I)}{G_{\sigma}(M)}$$
   so dark pixels outside the circle never bleed into valid interior pixels.

3. **Pixelwise Linear Regression (`fit_pixel_calibration`):**  
   At every valid pixel $(x, y)$, we fit a straight line relating linear brightness to knife-edge height $s$ (mm):
   $$I(x, y; s) = m(x, y) s + b(x, y), \qquad m(x, y) = \frac{\partial I}{\partial s} \quad (\text{brightness}/\text{mm})$$
   The resulting `slope`, `intercept`, `valid_pixels`, `positions_mm`, and diagnostics are saved to `output/calibration/calibration.npz`.

---

### 3. Brightness Change to Refractive-Index Gradient (`src/analysis.py: derive_gradient`)
For each test frame $I_{\text{test}}$ and heater-OFF reference $I_{\text{ref}}$ (optionally averaged across multiple reference shots with the plate already in place):

1. **Opaque Shadow Masking:**  
   If `min_reference_intensity > 0`, pixels where the smoothed reference is darker than this threshold (e.g., the solid metal plate blocking the top of the mirror) are masked out so only air pixels are analyzed.

2. **Ambient Baseline Detrending:**  
   Even a tiny $0.0005$ frame-to-frame LED/exposure drift integrated over thousands of pixels creates a large fake refractive-index ramp. In the undisturbed ambient region below `ambient_anchor_row`, $\Delta I$ should average to zero.
   - `ambient_detrend_mode: horizontal` computes a trimmed mean (`p02–p98`) per column in the ambient lower half and heavily smooths it horizontally (`sigma = 250 px`) to estimate a smooth baseline $b(x)$, subtracting $b(x)$ without extrapolating any tilt in $y$.
   - `ambient_detrend_mode: global` subtracts a single trimmed-mean scalar.

3. **Light-Spot Shift & Deflection Angle:**  
   After mask-aware smoothing of $\Delta I = I_{\text{test}} - I_{\text{ref}} - b(x)$, a positive light-spot shift $+\Delta s_{\text{spot}}$ is optically equivalent to moving the knife edge by $-\Delta s_{\text{blade}}$:
   $$\Delta s_{\text{spot}} = 10^{-3} \frac{-\Delta I}{m(x, y)} \quad (\text{meters})$$
   With the knife edge placed at the focal plane ($f_{\text{eff}}$) of the parabolic mirror, small-angle deflection gives (with $\sigma_{\text{sign}} \in \{+1, -1\}$ set by `angle_sign`):
   $$\theta_y = \sigma_{\text{sign}} \frac{\Delta s_{\text{spot}}}{f_{\text{eff}}}$$
   Integrating optical deflection through a test section of optical depth $L$ along the beam axis relates $\theta_y$ to the path-averaged vertical refractive-index gradient:
   $$\theta_y \approx \frac{L}{n_0} \frac{\partial n}{\partial y_{\text{up}}} \quad \Longrightarrow \quad \frac{\partial n}{\partial y_{\text{up}}} = \frac{n_0}{L} \theta_y$$
   - **Sign convention (`angle_sign: -1`):** Because the mirror/camera inverts the image vertically, the plate sits at the **top** of the image and ambient air sits below it. Moving **upward** in the image toward a hot plate, air gets hotter and $n$ **decreases** ($\partial n / \partial y_{\text{up}} < 0$). Since $m < 0$ and $\Delta I > 0$ in the hot boundary layer, $\Delta s_{\text{spot}} > 0$, so `angle_sign = -1` produces the physically correct $\partial n / \partial y_{\text{up}} < 0$ (and automatically flips to $\partial n / \partial y_{\text{up}} > 0$ for a cold plate).
   - Pixels whose equivalent blade position $s_{\text{equiv}} = s_{\text{ref}} - 10^3 \Delta s_{\text{spot}}$ falls outside the calibrated range $[s_{\min}, s_{\max}]$ are masked to `NaN` to prevent extrapolation.

---

### 4. Integrating $\partial n / \partial y$ to Refractive Index $n(x, y)$
We anchor the refractive index to ambient room air $n_0$ at `ambient_anchor_row` (well below the ~12–15 mm thermal boundary layer, avoiding thousands of rows of pure ambient noise) and integrate **upward** toward the plate at the top:

$$n_0 = 1 + \frac{K P}{R T_{\text{amb,K}}}$$

Two integration methods are implemented in `src/analysis.py`:

- **1D Column Integration (`integration_method: 1d` — `integrate_from_bottom`):**  
  Marches upward row-by-row in each column independently using the trapezoidal rule:
  $$n_{r,c} = n_{r+1,c} + \frac{1}{2} (g_{r+1,c} + g_{r,c}) \Delta y$$
  Simple and fast, but uncorrelated column noise accumulates into a 1D random walk, creating vertical stripes.

- **2D Regularized Poisson Integration (`integration_method: poisson` — `integrate_poisson_from_anchor`, default):**  
  Solves globally for $u(r, c) = n(r, c) - n_0$ on the 2D air mask above `ambient_anchor_row` by minimizing:
  $$J(u) = \sum_{\text{vert}} (u_{r,c} - u_{r+1,c} - h g_{r+1/2,c})^2 + \lambda \sum_{\text{horiz}} (u_{r,c+1} - u_{r,c})^2$$
  subject to the Dirichlet boundary condition $u = 0$ ($n = n_0$) for $r \ge r_{\text{anchor}}$ (`ambient_anchor_row`).
  - When $\lambda = 0$, this reduces identically to 1D column integration.
  - When $\lambda > 0$ (e.g., $\lambda \approx 1.0$), the horizontal smoothness term couples adjacent columns together, suppressing vertical random-walk stripes while preserving the 2D thermal boundary layer.
  - Solved via sparse direct elimination (`scipy.sparse.linalg.spsolve`) on a `poisson_downsample` (default `4×`, ~0.1 mm) grid and masked-interpolated back to full resolution.

---

### 5. Refractive Index to Air Temperature (`src/analysis.py: index_to_temperature`)
Using the **Gladstone–Dale relation** ($n - 1 = K\rho$, with $K = 2.25 \times 10^{-4}\text{ m}^3/\text{kg}$ for air) and the **Ideal Gas Law** ($P = \rho R T$, with $R = 287.05\text{ J/(kg}\cdot\text{K)}$):

$$\rho = \frac{n - 1}{K} \quad \Longrightarrow \quad T(^\circ\text{C}) = \frac{K P}{R(n - 1)} - 273.15$$

And by the chain rule, the vertical temperature gradient is:

$$\frac{\partial T}{\partial y} = -\frac{K P}{R(n - 1)^2} \frac{\partial n}{\partial y}$$

---

## Setup & Usage

### 1. Environment
Create/activate the virtual environment and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib opencv-python pyyaml tifffile rawpy
```

### 2. Configure `src/config.yaml`
Key settings in [src/config.yaml](src/config.yaml):
- `images.format`: `"arw"` (Sony RAW), `"jpg"`, `"tiff"`, or `"auto"` (from file extension).
- `images.reference`: Single file path or a list of heater-OFF reference paths (averaged pixel-by-pixel).
- `images.heated`: List of `{label, file, heater_reference_C}` test shots (supports both heated and cold plates).
- `calibration.roi`: `{x, y, width, height}` framing the circular schlieren mirror in original image pixels.
- `calibration.frames`: List of `{blade_mm, file}` unobstructed heater-OFF calibration frames.
- `calibration.smooth_sigma_px`: Mask-aware blur radius (px) applied before fitting calibration slope.
- `geometry`:
  - `f_eff_m`: Mirror focal length / knife-edge distance (m).
  - `optical_depth_m`: Test-section depth along the beam (m).
  - `meters_per_pixel`: Mirror physical diameter / mirror diameter in pixels (m/px).
  - `angle_sign`: `+1` or `-1` matching knife-edge & image-inversion orientation.
  - `ambient_anchor_row`: Row below which air is anchored at ambient $n_0$.
  - `integration_method`: `"poisson"` or `"1d"` (with `poisson_lambda` and `poisson_downsample`).
  - `ambient_detrend_mode`: `"horizontal"`, `"global"`, or `"none"`.
  - `min_reference_intensity`: Threshold to mask opaque object shadows in the reference image.

### 3. Run Calibration
Generates `output/calibration/calibration.npz`, `calibration_curve.png`, and `calibration_maps.png`:
```bash
.venv/bin/python src/calibration.py
# Headless (save figures without opening GUI windows):
.venv/bin/python src/calibration.py --no-show
```

### 4. Run Analysis
Generates `comparison_grid.png`, `hotplate_zoom.png`, `summary.csv`, and `<label>_fields.npz`:
```bash
# Run all conditions in config.yaml into output/analysis/
.venv/bin/python src/main.py

# Run specific labels into a separate subfolder (without overwriting previous outputs)
.venv/bin/python src/main.py --no-show \
  --labels hotplate_5321 hotplate_5322 \
  --out-dir output/analysis/my_run
```

---

## Practical Notes & Best Practices for Future Captures
- **Shoot `.ARW` RAW at lower ISO:** High-ISO noise (e.g., ISO 20000) dominates single-pixel $\Delta I$ and drives integration noise; increasing LED brightness or exposure time to lower ISO dramatically improves SNR.
- **Keep the plate in place for reference shots & average multiple frames:** Capturing 3–10 heater-OFF reference shots with the plate already positioned eliminates opaque-shadow subtraction artifacts and cuts reference noise by $\sqrt{N}$.
- **Spread calibration heights evenly around the operating point:** Taking 3 repeats per height across a smooth sweep bracketing the reference knife-edge position reduces slope bias and sensitivity to LED flicker or micrometer backlash.
- **Account for effective optical depth $L_{\text{eff}}$:** Warm or cold air spilling past the physical edges of the plate along the beam increases the effective path length $L_{\text{eff}} > L_{\text{plate}}$, which can cause reconstructed $\Delta T$ to scale higher than the nominal plate temperature if $L_{\text{plate}}$ is used directly.
