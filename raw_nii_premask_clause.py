# Preprocessing of .nii.gz files before mask generation and PNG conversion, aligned to the WHS atlas.
# Per scan: reorient -> N4 -> coverage-aware translation search -> rigid -> similarity (bounded scale)
#           -> B-spline -> warp WHS hypothalamus into raw space -> automatic sanity checks.
# Handles thick-slice slabs (coronal / axial / sagittal) and 3D volumes from mixed protocols.
# The raw image stays on its native grid (axes only reordered); only the masks are moved. Needs SimpleITK 2.x.

import os
import glob
import csv
import json
import time
import hashlib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------- config -----------------------------
HYPOTHALAMUS_ID = 48
NON_BRAIN_IDS = [35, 41, 45, 70, 119, 120, 121, 122, 162, 504]  # nerves, inner ear, spinal cord
TEMPLATE_SPACING_MM = 0.15
REORIENT_TO = "RAS"             # every scan's axes are reordered to this orientation code on load (no resampling)
# translation search, coarse -> fine: (range along the coverage axis mm, other axes mm, step mm)
SEARCH_SCHEDULE = [(25.0, 14.0, 2.0), (25.0, 14.0, 2.0), (4.0, 4.0, 1.0), (1.5, 1.5, 0.5)]
COARSE_MM = 0.35                # the search runs on copies block-averaged to about this spacing
MAX_METRIC_VOXELS = 400_000     # above this, the metric uses a fixed random subset (large 3D volumes)
MI_BINS = 32
USE_BSPLINE = True
BSPLINE_MESH = 6                # control-point mesh per axis (a slab axis uses 1)
BRAIN_MASK_DILATE_MM = 1.0
ATLAS_MASK_DILATE_MM = 0.3
SLAB_MIN_RATIO = 2.5            # thickest spacing >= this x the next one -> thick-slice slab, otherwise 3D
INCLUDE_PLANES = ("coronal", "3d")   # any of "coronal", "axial", "sagittal", "3d"
FOV_INPLANE_MM = (10.0, 80.0)   # plausible range for the two largest field-of-view extents
MIN_BRAIN_OVERLAP_REL = 0.75    # search constraint, relative to the best coverage this scan can achieve
FLAG_MIN_FOV_REL = 0.85         # flag threshold on the same relative scale (set from the pilot)
ALLOW_SCALE = True
SCALE_BOUNDS = (0.85, 1.20)
SIMULATE_SLICE_THICKNESS = True # slabs only
BRAIN_EXTENT_MM = (12.0, 22.0)
MIN_DICE_BRAIN = 0.80
MIN_BRAIN_IN_HEAD = 0.95
QC_MAX_SLICES = 24              # 3D volumes: QC shows evenly spaced slices + hypothalamus slices
N4_MAX_VOXELS = 1_000_000       # larger images get N4 on a downsampled copy

RAW_BRAIN_MASK_DIR = None
RAW_BRAIN_MASK_SUFFIX = "_brainmask.nii.gz"
WHS_LABEL_DESC = None
SAVE_ORIENTATION_QC = True      # keep on for the pilot (new protocol groups), off for the full run

# ----------------------------- batch -----------------------------
INVENTORY_ONLY = False
N_WORKERS = 4
THREADS_PER_WORKER = max(1, (os.cpu_count() or 4) // N_WORKERS)
INCLUDE_PATTERN = ""            # keep whatever value worked in your inventory run
EXCLUDE_PATTERNS = ["bold", "func", "sbref"]
RERUN_ERRORS = True
REF_NAMES = ["template", "hypo", "brain", "moving_mask"]


# ----------------------------- geometry -----------------------------
def scan_geometry(size, spacing, direction):
    """slab axis (or None), plane name, coverage axis (smallest FOV), view axis (2D slicing / QC)."""
    sp = np.array(spacing, float)
    fov = np.array(size, float) * sp
    D = np.array(direction, float).reshape(3, 3)          # columns: physical (LPS) direction of each index axis
    order = np.argsort(sp)[::-1]
    slab = int(order[0]) if sp[order[0]] >= SLAB_MIN_RATIO * sp[order[1]] else None
    plane = ("sagittal", "coronal", "axial")[int(np.argmax(np.abs(D[:, slab])))] if slab is not None else "3d"
    cov_axis = int(np.argmin(fov))
    view_axis = slab if slab is not None else int(np.argmax(np.abs(D[1, :])))   # 3D: cut along A-P (coronal)
    return slab, plane, cov_axis, view_axis


def geometry(img):
    return scan_geometry(img.GetSize(), img.GetSpacing(), img.GetDirection())


def inplane_axes(view_axis):
    """Image axes that become (rows, cols) of a 2D slice taken along view_axis."""
    rows, cols = [a for a in (2, 1, 0) if a != view_axis]
    return rows, cols


def to_slices(img, view_axis):
    return np.moveaxis(sitk.GetArrayFromImage(img), 2 - view_axis, 0)


# ----------------------------- reference -----------------------------
def orientation_code(direction):
    try:
        return sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(direction)
    except Exception:
        return str(np.round(np.array(direction).reshape(3, 3), 2).tolist())


def report_label_name(path, label_id):
    if not path or not os.path.exists(path):
        print(f"[INFO] No label description file given: check that ID {label_id} is the hypothalamic region.")
        return
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split(maxsplit=7)
            if len(parts) == 8 and parts[0] == str(label_id):
                name = parts[7].strip('"')
                print(f"Label {label_id} = {name}")
                return
    print(f"[WARN] Label {label_id} not found in {path}")


def load_reference(template_t2_path, atlas_label_path, label_desc_path=None):
    print("Loading Waxholm reference space...")
    template = sitk.ReadImage(template_t2_path, sitk.sitkFloat32)
    atlas = sitk.ReadImage(atlas_label_path)
    if template.GetSize() != atlas.GetSize():
        raise ValueError(f"Template {template.GetSize()} and atlas {atlas.GetSize()} differ in size")
    atlas.CopyInformation(template)

    hypo_bin = sitk.BinaryThreshold(atlas, HYPOTHALAMUS_ID, HYPOTHALAMUS_ID, 1, 0)
    if int(sitk.GetArrayFromImage(hypo_bin).sum()) == 0:
        raise ValueError(f"Label {HYPOTHALAMUS_ID} is empty in the atlas")
    report_label_name(label_desc_path, HYPOTHALAMUS_ID)
    hypo = sitk.Cast(hypo_bin, sitk.sitkFloat32)

    brain_bin = atlas > 0
    for i in NON_BRAIN_IDS:
        brain_bin = brain_bin & (atlas != i)
    brain_bin = sitk.RelabelComponent(sitk.ConnectedComponent(brain_bin), sortByObjectSize=True) == 1
    brain = sitk.Cast(sitk.BinaryFillhole(brain_bin), sitk.sitkFloat32)

    f = max(1, int(round(TEMPLATE_SPACING_MM / template.GetSpacing()[0])))
    if f > 1:
        template = sitk.BinShrink(template, [f] * 3)
        hypo = sitk.BinShrink(hypo, [f] * 3)
        brain = sitk.BinShrink(brain, [f] * 3)

    radius = [max(1, int(round(ATLAS_MASK_DILATE_MM / sp))) for sp in template.GetSpacing()]
    moving_mask = sitk.BinaryDilate(sitk.Cast(brain > 0.5, sitk.sitkUInt8), radius)
    print(f"Reference downsampled by {f}x -> spacing {np.round(template.GetSpacing(), 3)} mm, "
          f"orientation {orientation_code(template.GetDirection())}")
    return template, hypo, brain, moving_mask


def brain_points(brain_lr):
    """Physical coordinates and weights of atlas brain voxels (for expected-coverage calculations)."""
    arr = sitk.GetArrayFromImage(brain_lr)
    zyx = np.nonzero(arr > 0)
    w = arr[zyx].astype(float)
    idx = np.stack(zyx[::-1], 1).astype(float)
    D = np.array(brain_lr.GetDirection()).reshape(3, 3)
    pts = np.array(brain_lr.GetOrigin()) + (idx * np.array(brain_lr.GetSpacing())) @ D.T
    return pts, w


def expected_coverage(fixed, cov_axis, pts, w):
    """Largest fraction of the atlas brain that fits inside this scan's extent along its coverage axis."""
    v = np.array(fixed.GetDirection()).reshape(3, 3)[:, cov_axis]
    width = fixed.GetSize()[cov_axis] * fixed.GetSpacing()[cov_axis]
    order = np.argsort(pts @ v)
    p = (pts @ v)[order]
    cw = np.cumsum(w[order])
    end = np.searchsorted(p, p + width, side="right") - 1
    best = np.max(cw[end] - np.concatenate([[0.0], cw[:-1]]))
    return float(min(1.0, best / cw[-1]))


# ----------------------------- helpers -----------------------------
def dilate(mask, mm, slab_axis=None):
    radius = [max(1, int(round(mm / sp))) for sp in mask.GetSpacing()]
    if slab_axis is not None:
        radius[slab_axis] = 0   # thick slices: never dilate into neighbouring slices
    return sitk.BinaryDilate(sitk.Cast(mask, sitk.sitkUInt8), radius)


def centroid(mask):
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.Cast(mask > 0.5, sitk.sitkUInt8))
    if not stats.HasLabel(1):
        raise RuntimeError("empty mask, cannot compute centroid")
    return np.array(stats.GetCentroid(1))


def header_check(img, name, brain_mask=None):
    fov = np.array(img.GetSize(), float) * np.array(img.GetSpacing())
    inplane = np.sort(fov)[1:]
    if inplane.min() < FOV_INPLANE_MM[0] or inplane.max() > FOV_INPLANE_MM[1]:
        print(f"\n[WARN] {name}: FOV {np.round(fov, 1)} mm looks implausible; check the header spacing.")
    if brain_mask is not None:
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(sitk.Cast(brain_mask > 0, sitk.sitkUInt8))
        if stats.HasLabel(1):
            ext = np.array(stats.GetBoundingBox(1)[3:], float) * np.array(img.GetSpacing())
            if not BRAIN_EXTENT_MM[0] <= np.sort(ext)[-1] <= BRAIN_EXTENT_MM[1] + 10:
                print(f"\n[WARN] {name}: brain extent {np.round(ext, 1)} mm: check the header spacing.")


def load_raw_brain_mask(base_name, raw):
    if RAW_BRAIN_MASK_DIR is None:
        return None
    p = os.path.join(RAW_BRAIN_MASK_DIR, base_name + RAW_BRAIN_MASK_SUFFIX)
    if not os.path.exists(p):
        return None
    m = sitk.DICOMOrient(sitk.Cast(sitk.ReadImage(p) > 0, sitk.sitkUInt8), REORIENT_TO)
    if m.GetSize() == raw.GetSize():
        m.CopyInformation(raw)
    else:
        m = sitk.Resample(m, raw, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return m


def foreground_mask(img):
    m = sitk.LiThreshold(img, 0, 1)  # (inside=0, outside=1) -> bright tissue = 1
    m = sitk.BinaryMorphologicalClosing(m, [1, 1, 1])
    m = sitk.RelabelComponent(sitk.ConnectedComponent(m), sortByObjectSize=True) == 1
    return sitk.Cast(sitk.BinaryFillhole(m), sitk.sitkUInt8)


def n4_correct(raw, mask):
    """N4 bias correction; large images are corrected on a downsampled copy and the field applied at full size."""
    if np.prod(raw.GetSize()) <= N4_MAX_VOXELS:
        return sitk.N4BiasFieldCorrection(raw, mask)
    shrink = [max(1, int(round(COARSE_MM / s))) for s in raw.GetSpacing()]
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.Execute(sitk.Shrink(raw, shrink), sitk.Shrink(mask, shrink))
    log_bias = sitk.Cast(n4.GetLogBiasFieldAsImage(raw), sitk.sitkFloat32)
    return sitk.Cast(raw / sitk.Exp(log_bias), sitk.sitkFloat32)


def simulate_slice_profile(template, fixed, slab_axis):
    """Blur the template along the axis matching the raw slice direction (FWHM = slice spacing)."""
    D_f = np.array(fixed.GetDirection()).reshape(3, 3)
    D_t = np.array(template.GetDirection()).reshape(3, 3)
    ax_t = int(np.argmax(np.abs(D_t.T @ D_f[:, slab_axis])))
    sigma = [0.5 * sp for sp in template.GetSpacing()]
    sigma[ax_t] = max(sigma[ax_t], fixed.GetSpacing()[slab_axis] / 2.355)
    return sitk.SmoothingRecursiveGaussian(template, sigma)


def slice_average(img, fixed, slab_axis):
    """Average a label/fraction map over the raw slice thickness along the matching atlas axis."""
    D_f = np.array(fixed.GetDirection()).reshape(3, 3)
    D_t = np.array(img.GetDirection()).reshape(3, 3)
    ax_t = int(np.argmax(np.abs(D_t.T @ D_f[:, slab_axis])))
    radius = [0, 0, 0]
    n_vox = int(round(fixed.GetSpacing()[slab_axis] / img.GetSpacing()[ax_t]))
    radius[ax_t] = max(0, (n_vox - 1) // 2)
    return sitk.BoxMean(img, radius)


def make_reg(fixed_mask=None, moving_mask=None, n_vox=None):
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=MI_BINS)
    if n_vox and n_vox > MAX_METRIC_VOXELS:
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(MAX_METRIC_VOXELS / n_vox, 1234)   # fixed seed: reproducible
    else:
        reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    if fixed_mask is not None:
        reg.SetMetricFixedMask(fixed_mask)
    if moving_mask is not None:
        reg.SetMetricMovingMask(moving_mask)
    return reg


def set_levels(reg, shrink, sigmas_mm):
    reg.SetShrinkFactorsPerLevel(shrink)
    reg.SetSmoothingSigmasPerLevel(sigmas_mm)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()


def evaluate(fixed, moving, tx, fixed_mask=None, moving_mask=None, n_vox=None):
    reg = make_reg(fixed_mask, moving_mask, n_vox)
    reg.SetOptimizerAsGradientDescent(1.0, 1)
    reg.SetInitialTransform(tx, inPlace=False)
    return reg.MetricEvaluate(fixed, moving)


def label_fraction_in_fov(fixed, label_lr, tx, total_mm3):
    """Fraction of an atlas label inside the raw FOV, corrected for similarity scale (fixed -> moving mapping)."""
    inside = float(sitk.GetArrayFromImage(sitk.Resample(label_lr, fixed, tx, sitk.sitkLinear, 0.0)).sum())
    vol = inside * float(np.prod(fixed.GetSpacing()))
    s = tx.GetScale() if isinstance(tx, sitk.Similarity3DTransform) else 1.0
    return vol * s ** 3 / max(total_mm3, 1e-9)


def safe_evaluate(fixed, moving, tx, fixed_mask, moving_mask, brain_lr, brain_total, min_frac, n_vox):
    if label_fraction_in_fov(fixed, brain_lr, tx, brain_total) < min_frac:
        return np.inf
    try:
        return evaluate(fixed, moving, tx, fixed_mask, moving_mask, n_vox)
    except RuntimeError:
        return np.inf


def try_execute(reg, fixed, moving, label):
    try:
        reg.Execute(fixed, moving)
        return True
    except RuntimeError as e:
        print(f"\n[WARN] {label} stage failed, keeping previous transform: {str(e).splitlines()[0][:90]}")
        return False


def make_similarity(center, translation):
    tx = sitk.Similarity3DTransform()
    tx.SetCenter(tuple(float(v) for v in center))
    tx.SetTranslation(tuple(float(v) for v in translation))
    return tx


def search_translation(fixed, moving, fixed_mask, moving_mask, slab, cov_axis, brain_lr, c_f, c_m, min_frac):
    """Coordinate-wise translation search on coarse copies, wide -> fine, starting from brain centroids."""
    f_fix = [1 if a == slab else max(1, int(round(COARSE_MM / sp))) for a, sp in enumerate(fixed.GetSpacing())]
    f_mov = [max(1, int(round(COARSE_MM / sp))) for sp in moving.GetSpacing()]
    fixed_c = sitk.BinShrink(fixed, f_fix)
    moving_c = sitk.BinShrink(moving, f_mov)
    mask_c = sitk.Cast(sitk.BinShrink(sitk.Cast(fixed_mask, sitk.sitkFloat32), f_fix) > 0.5, sitk.sitkUInt8)
    n_c = int(np.prod(fixed_c.GetSize()))
    brain_total = float(sitk.GetArrayFromImage(brain_lr).sum()) * float(np.prod(brain_lr.GetSpacing()))

    base_t = c_m - c_f
    t = base_t.copy()
    D = np.array(fixed.GetDirection()).reshape(3, 3)
    best_val = np.inf
    for rng_cov, rng_in, step in SEARCH_SCHEDULE:
        for ax in [cov_axis] + [a for a in range(3) if a != cov_axis]:
            rng = rng_cov if ax == cov_axis else rng_in
            best_off, best_val = 0.0, np.inf
            for off in np.arange(-rng, rng + 1e-6, step):
                val = safe_evaluate(fixed_c, moving_c, make_similarity(c_f, t + off * D[:, ax]),
                                    mask_c, moving_mask, brain_lr, brain_total, min_frac, n_c)
                if val < best_val:  # Mattes MI is returned negated: lower = better
                    best_val, best_off = val, off
            t = t + best_off * D[:, ax]
    if not np.isfinite(best_val):
        raise RuntimeError("translation search found no candidate with enough atlas brain inside the FOV")
    offset_mm = float(np.dot(t - base_t, D[:, cov_axis]))
    return t, offset_mm, brain_total


def atlas_brain_mask(fixed, brain_lr, tx, slab_axis):
    m = sitk.Cast(sitk.Resample(brain_lr, fixed, tx, sitk.sitkLinear, 0.0) > 0.5, sitk.sitkUInt8)
    return dilate(m, BRAIN_MASK_DILATE_MM, slab_axis)


# ----------------------------- QC images -----------------------------
def qc_slices(h):
    n = h.shape[0]
    if n <= QC_MAX_SLICES:
        return list(range(n))
    hyp = np.where(h.reshape(n, -1).any(1))[0]
    k = min(len(hyp), QC_MAX_SLICES // 2)
    even = np.linspace(0, n - 1, QC_MAX_SLICES - k).round().astype(int)
    hyp = hyp[np.linspace(0, len(hyp) - 1, k).round().astype(int)] if k else hyp
    return sorted(set(even.tolist()) | set(hyp.tolist()))


def save_fig(fig, out_png, dpi):
    try:
        fig.savefig(out_png, dpi=dpi)
    except OSError as e:
        alt = out_png.replace(".png", f"_{os.getpid()}_{np.random.randint(1e6)}.png")
        print(f"\n[WARN] could not write {os.path.basename(out_png)} ({e.strerror}); trying {os.path.basename(alt)}")
        try:
            fig.savefig(alt, dpi=dpi)
        except OSError:
            print("[WARN] QC image skipped")
    finally:
        plt.close(fig)


def save_qc(img, hypo_mask, brain_mask, view_axis, out_png, title):
    a, h, b = to_slices(img, view_axis), to_slices(hypo_mask, view_axis), to_slices(brain_mask, view_axis)
    sel = qc_slices(h)
    rows_ax, cols_ax = inplane_axes(view_axis)
    sp = img.GetSpacing()
    aspect = sp[rows_ax] / sp[cols_ax]
    ncol = min(len(sel), 6)
    nrow = int(np.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.3 * nrow))
    axes = np.atleast_1d(axes).ravel()
    vmax = np.percentile(a[sel], 99.5)
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, sel):
        ax.imshow(a[i], cmap="gray", vmin=0, vmax=vmax, origin="lower", aspect=aspect)
        if b[i].any() and not b[i].all():
            ax.contour(b[i], levels=[0.5], colors="c", linewidths=0.6)
        if h[i].any() and not h[i].all():
            ax.contour(h[i], levels=[0.5], colors="r", linewidths=1.0)
        ax.set_title(f"slice {i}", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    save_fig(fig, out_png, 110)


def save_qc_zoom(img, hypo_mask, view_axis, out_png, title, half_mm=4.0, max_panels=8):
    a, h = to_slices(img, view_axis), to_slices(hypo_mask, view_axis)
    idx = np.where(h.reshape(h.shape[0], -1).any(1))[0]
    if idx.size == 0:
        return
    sl = list(range(max(idx[0] - 1, 0), min(idx[-1] + 2, a.shape[0])))
    if len(sl) > max_panels:
        sl = [sl[i] for i in np.linspace(0, len(sl) - 1, max_panels).round().astype(int)]
    rr, cc = np.nonzero(h[idx].any(0))
    cy, cx = int(rr.mean()), int(cc.mean())
    rows_ax, cols_ax = inplane_axes(view_axis)
    sp = img.GetSpacing()
    ry, rx = int(round(half_mm / sp[rows_ax])), int(round(half_mm / sp[cols_ax]))
    y0, y1 = max(cy - ry, 0), min(cy + ry, a.shape[1])
    x0, x1 = max(cx - rx, 0), min(cx + rx, a.shape[2])

    fig, axes = plt.subplots(1, len(sl), figsize=(3.2 * len(sl), 3.4))
    axes = np.atleast_1d(axes)
    vmax = np.percentile(a[sl, y0:y1, x0:x1], 99.5)
    for ax, i in zip(axes, sl):
        ax.imshow(a[i, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=vmax, origin="lower",
                  aspect=sp[rows_ax] / sp[cols_ax])
        crop = h[i, y0:y1, x0:x1]
        if crop.any():
            ax.contour(crop, levels=[0.5], colors="r", linewidths=1.2)
        ax.set_title(f"slice {i}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    save_fig(fig, out_png, 150)


# ----------------------------- per scan -----------------------------
def register_and_warp(raw, template, hypo_lr, brain_lr, moving_mask, brain_pts, raw_brain=None, orient_png=None):
    fixed = raw
    slab, plane, cov_axis, view_axis = geometry(fixed)
    n_vox = int(np.prod(fixed.GetSize()))
    s = min(fixed.GetSpacing())
    fg = foreground_mask(fixed)
    flags = []
    exp_cov = expected_coverage(fixed, cov_axis, *brain_pts)
    min_frac = MIN_BRAIN_OVERLAP_REL * exp_cov

    if raw_brain is not None:
        fixed_mask = dilate(raw_brain, BRAIN_MASK_DILATE_MM, slab)
        c_f = centroid(raw_brain)
        fixed_mask_type = "brain"
    else:
        fixed_mask = fg
        c_f = centroid(fg)
        fixed_mask_type = "head"
    c_m = centroid(brain_lr)

    if slab is not None and SIMULATE_SLICE_THICKNESS:
        template_b = simulate_slice_profile(template, fixed, slab)
        hypo_lr = slice_average(hypo_lr, fixed, slab)
        brain_lr = slice_average(brain_lr, fixed, slab)
    else:
        template_b = template
    template_m = sitk.Mask(template_b, moving_mask)
    hypo_total = float(sitk.GetArrayFromImage(hypo_lr).sum()) * float(np.prod(hypo_lr.GetSpacing()))

    # 0) orientation QC: template on the raw grid with centroid initialization only
    if orient_png:
        tx0 = make_similarity(c_f, c_m - c_f)
        t0 = sitk.Resample(template_b, fixed, tx0, sitk.sitkLinear, 0.0)
        h0 = sitk.Cast(sitk.Resample(hypo_lr, fixed, tx0, sitk.sitkLinear, 0.0) > 0.5, sitk.sitkUInt8)
        b0 = sitk.Cast(sitk.Resample(brain_lr, fixed, tx0, sitk.sitkLinear, 0.0) > 0.5, sitk.sitkUInt8)
        save_qc(t0, h0, b0, view_axis, orient_png,
                f"Template on raw grid, initialization only ({plane}): anatomy must match the raw orientation")

    # 1) translation search (coverage axis first)
    translation, offset_mm, brain_total = search_translation(
        fixed, template_m, fixed_mask, moving_mask, slab, cov_axis, brain_lr, c_f, c_m, min_frac)
    tx = make_similarity(c_f, translation)

    # 2) rigid refinement (scale frozen)
    reg = make_reg(fixed_mask, moving_mask, n_vox)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=150,
                                      convergenceMinimumValue=1e-7, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetOptimizerWeights([1, 1, 1, 1, 1, 1, 0])  # versor(3), translation(3), scale(1)
    set_levels(reg, [2, 1], [1.0 * s, 0.0])
    reg.SetInitialTransform(tx, inPlace=True)
    try_execute(reg, fixed, template_m, "rigid")
    tx_rigid = sitk.Similarity3DTransform(tx)

    # 3) similarity (isotropic scale), bounded
    sim_mask = fixed_mask if raw_brain is not None else atlas_brain_mask(fixed, brain_lr, tx, slab)
    reg = make_reg(sim_mask, moving_mask, n_vox)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=150,
                                      convergenceMinimumValue=1e-7, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    if not ALLOW_SCALE:
        reg.SetOptimizerWeights([1, 1, 1, 1, 1, 1, 0])
    set_levels(reg, [2, 1], [1.0 * s, 0.0])
    reg.SetInitialTransform(tx, inPlace=True)
    try_execute(reg, fixed, template_m, "similarity")
    scale_raw = tx.GetScale()

    scale_rejected = False
    if not SCALE_BOUNDS[0] <= scale_raw <= SCALE_BOUNDS[1]:
        flags.append(f"scale_{scale_raw:.2f}_rejected")
        tx = tx_rigid
        scale_rejected = True

    frac_fov = label_fraction_in_fov(fixed, brain_lr, tx, brain_total)
    fov_rel = frac_fov / max(exp_cov, 1e-6)
    if fov_rel < FLAG_MIN_FOV_REL:
        flags.append("low_fov_overlap")
    hypo_frac = label_fraction_in_fov(fixed, hypo_lr, tx, hypo_total)

    # bring template + labels onto the raw grid with the similarity transform
    template_s = sitk.Resample(template_m, fixed, tx, sitk.sitkLinear, 0.0, template_m.GetPixelID())
    mov_mask_s = sitk.Resample(moving_mask, fixed, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    hypo_s = sitk.Resample(hypo_lr, fixed, tx, sitk.sitkLinear, 0.0)
    brain_s = sitk.Resample(brain_lr, fixed, tx, sitk.sitkLinear, 0.0)
    metric_mask = fixed_mask if raw_brain is not None else atlas_brain_mask(fixed, brain_lr, tx, slab)

    identity = sitk.Transform(3, sitk.sitkIdentity)
    metric_before = evaluate(fixed, template_s, identity, metric_mask, mov_mask_s, n_vox)
    metric_after = metric_before
    warped_hypo, warped_brain = hypo_s, brain_s
    used_bspline = False
    bs_used_tx = None

    # 4) coarse B-spline (single control point along a slab axis), accepted only if the metric improves
    if USE_BSPLINE:
        try:
            mesh = [BSPLINE_MESH] * 3
            if slab is not None:
                mesh[slab] = 1
            bs = sitk.BSplineTransformInitializer(fixed, mesh)
            reg = make_reg(metric_mask, mov_mask_s, n_vox)
            reg.SetInitialTransformAsBSpline(bs, inPlace=False, scaleFactors=[1, 1])
            reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=100,
                                     maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=1000,
                                     costFunctionConvergenceFactor=1e7)
            set_levels(reg, [2, 1], [1.0 * s, 0.0])
            bs_final = reg.Execute(fixed, template_s)
            metric_after = evaluate(fixed, template_s, bs_final, metric_mask, mov_mask_s, n_vox)
            if metric_after < metric_before - 1e-3:
                warped_hypo = sitk.Resample(hypo_s, fixed, bs_final, sitk.sitkLinear, 0.0)
                warped_brain = sitk.Resample(brain_s, fixed, bs_final, sitk.sitkLinear, 0.0)
                used_bspline = True
                bs_used_tx = bs_final
            else:
                metric_after = metric_before
        except RuntimeError as e:
            print(f"\n[WARN] B-spline stage failed, keeping similarity result: {e}")
            metric_after, warped_hypo, warped_brain, used_bspline = metric_before, hypo_s, brain_s, False

    hypo_mask = sitk.Cast(warped_hypo > 0.5, sitk.sitkUInt8)
    atlas_brain = sitk.Cast(warped_brain > 0.5, sitk.sitkUInt8)

    # 5) automatic sanity checks
    in_head = None
    dice = None
    if raw_brain is not None:
        ov = sitk.LabelOverlapMeasuresImageFilter()
        ov.Execute(raw_brain, atlas_brain)
        dice = ov.GetDiceCoefficient()
        if dice < MIN_DICE_BRAIN:
            flags.append("low_brain_dice")
    else:
        ab = sitk.GetArrayFromImage(atlas_brain).astype(bool)
        in_head = (ab & sitk.GetArrayFromImage(fg).astype(bool)).sum() / max(ab.sum(), 1)
        if in_head < MIN_BRAIN_IN_HEAD:
            flags.append("brain_outside_head")
    if sitk.GetArrayFromImage(hypo_mask).sum() == 0 and hypo_frac >= 0.5:
        flags.append("empty_hypo")   # hypothalamus should be in the FOV, but the mask is empty

    info = dict(plane=plane, slab_axis="" if slab is None else slab, view_axis=view_axis, cov_axis=cov_axis,
                offset_mm=round(float(offset_mm), 2), scale=round(tx.GetScale(), 3), scale_raw=round(scale_raw, 3),
                scale_rejected=scale_rejected, expected_cov=round(exp_cov, 3),
                brain_frac_fov=round(float(frac_fov), 3), fov_rel=round(float(fov_rel), 3),
                hypo_frac_fov=round(float(hypo_frac), 3), fixed_mask=fixed_mask_type,
                metric_sim=round(metric_before, 4), metric_final=round(metric_after, 4),
                bspline_used=used_bspline, dice_brain=None if dice is None else round(dice, 3),
                brain_in_head=None if in_head is None else round(float(in_head), 3),
                flags=";".join(flags))
    return hypo_mask, atlas_brain, info, (tx, bs_used_tx)


# ----------------------------- batch running -----------------------------
def reference_cache_key(template_path, atlas_path):
    cfg = (template_path, atlas_path, TEMPLATE_SPACING_MM, HYPOTHALAMUS_ID,
           tuple(NON_BRAIN_IDS), ATLAS_MASK_DILATE_MM)
    return hashlib.md5(repr(cfg).encode()).hexdigest()[:8]


def build_reference_cache(template_path, atlas_path, cache_dir, key, label_desc=None):
    paths = [os.path.join(cache_dir, f"ref_{key}_{n}.nii.gz") for n in REF_NAMES]
    if all(os.path.exists(p) for p in paths):
        print(f"Using cached reference ({key})")
        return
    os.makedirs(cache_dir, exist_ok=True)
    for img, p in zip(load_reference(template_path, atlas_path, label_desc), paths):
        sitk.WriteImage(img, p)


def build_inventory(paths, out_csv):
    """Header-only pass: filter files, classify acquisition plane, group scans by protocol."""
    rows, todo = [], []
    for p in paths:
        name = os.path.basename(p).replace(".nii.gz", "")
        row = dict(subject=name, path=p, included=False, reason="", plane="", coverage_mm="", group="")
        r = sitk.ImageFileReader()
        r.SetFileName(p)
        try:
            r.ReadImageInformation()
        except RuntimeError as e:
            row["reason"] = f"unreadable: {str(e).splitlines()[0][:80]}"
            rows.append(row)
            continue
        if r.GetDimension() != 3:
            row["reason"] = f"{r.GetDimension()}D image"
        elif (INCLUDE_PATTERN and INCLUDE_PATTERN not in name) or any(x in name.lower() for x in EXCLUDE_PATTERNS):
            row["reason"] = "name filter"
        else:
            size, sp, d = r.GetSize(), r.GetSpacing(), r.GetDirection()
            slab, plane, cov_axis, _ = scan_geometry(size, sp, d)
            fov = np.array(size, float) * np.array(sp)
            inplane = np.sort(fov)[1:]
            row.update(plane=plane, coverage_mm=round(float(fov[cov_axis]), 1))
            if inplane.min() < FOV_INPLANE_MM[0] or inplane.max() > FOV_INPLANE_MM[1]:
                row["reason"] = f"implausible FOV: {np.round(fov, 1).tolist()} mm"
            elif plane not in INCLUDE_PLANES:
                row["reason"] = f"plane: {plane}"
            else:
                spacing = tuple(round(float(s), 3) for s in sp)
                row.update(included=True, group=f"{tuple(size)} | {spacing} | {orientation_code(d)} | {plane}")
                todo.append(p)
        rows.append(row)

    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["subject"])
        w.writeheader()
        w.writerows(rows)

    count = lambda key: {k: sum(1 for r in rows if key(r) == k) for k in {key(r) for r in rows}}
    groups = count(lambda r: r["group"] if r["included"] else None)
    groups.pop(None, None)
    print(f"\nInventory: {len(todo)} of {len(paths)} files included, {len(groups)} protocol groups:")
    for g, n in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {g}")
    planes = count(lambda r: r["plane"] or "-")
    print("By plane (before the plane filter): " + ", ".join(f"{k} {v}" for k, v in sorted(planes.items())))
    skipped = count(lambda r: r["reason"].split(":")[0] if not r["included"] else None)
    skipped.pop(None, None)
    for reason, n in sorted(skipped.items(), key=lambda kv: -kv[1]):
        print(f"  skipped {n:5d}  {reason}")
    return todo


_REF, _BRAIN_PTS = None, None


def _init_worker(cache_dir, key):
    global _REF, _BRAIN_PTS
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(THREADS_PER_WORKER)
    _REF = [sitk.ReadImage(os.path.join(cache_dir, f"ref_{key}_{n}.nii.gz")) for n in REF_NAMES]
    _BRAIN_PTS = brain_points(_REF[2])


def _process_one(img_path, output_dir):
    template, hypo_lr, brain_lr, moving_mask = _REF
    base_name = os.path.basename(img_path).replace(".nii.gz", "")
    out = lambda *parts: os.path.join(output_dir, *parts)
    t0 = time.time()
    try:
        raw = sitk.DICOMOrient(sitk.ReadImage(img_path, sitk.sitkFloat32), REORIENT_TO)
        raw_brain = load_raw_brain_mask(base_name, raw)
        header_check(raw, base_name, raw_brain)
        img_corrected = n4_correct(raw, foreground_mask(raw))

        orient_png = out("qc", f"{base_name}_orient.png") if SAVE_ORIENTATION_QC else None
        hypo_mask, atlas_brain, info, (tx_sim, tx_bs) = register_and_warp(
            img_corrected, template, hypo_lr, brain_lr, moving_mask, _BRAIN_PTS, raw_brain, orient_png)

        sitk.WriteImage(img_corrected, out("images_3d", f"{base_name}_preproc.nii.gz"))
        mask_dir = "masks_3d_flagged" if info["flags"] else "masks_3d"
        sitk.WriteImage(hypo_mask, out(mask_dir, f"{base_name}_mask.nii.gz"))
        sitk.WriteTransform(tx_sim, out("transforms", f"{base_name}_sim.tfm"))
        if tx_bs is not None:
            sitk.WriteTransform(tx_bs, out("transforms", f"{base_name}_bspline.tfm"))

        arr = to_slices(hypo_mask, info["view_axis"])
        per_slice = arr.reshape(arr.shape[0], -1).sum(1)
        info.update(subject=base_name, mask_voxels=int(per_slice.sum()),
                    mask_voxels_per_slice=" ".join(str(int(v)) for v in per_slice))

        title = (f"{base_name} | {info['plane']} | offset {info['offset_mm']} mm | scale {info['scale']} | "
                 f"FOV rel {info['fov_rel']} | B-spline {'on' if info['bspline_used'] else 'off'}"
                 + (f" | FLAGS: {info['flags']}" if info["flags"] else ""))
        save_qc(img_corrected, hypo_mask, atlas_brain, info["view_axis"], out("qc", f"{base_name}_qc.png"), title)
        save_qc_zoom(img_corrected, hypo_mask, info["view_axis"], out("qc", f"{base_name}_qc_zoom.png"), base_name)

        info.update(status="flagged" if info["flags"] else "ok", seconds=round(time.time() - t0, 1))
        return info
    except Exception as e:
        with open(out("errors", f"{base_name}.txt"), "w") as fe:
            fe.write(traceback.format_exc())
        return dict(subject=base_name, status="error", seconds=round(time.time() - t0, 1),
                    flags=f"error: {str(e).splitlines()[0][:150]}" if str(e) else "error")


LOG_FIELDS = ["subject", "status", "seconds", "plane", "slab_axis", "view_axis", "cov_axis", "offset_mm",
              "scale", "scale_raw", "scale_rejected", "expected_cov", "brain_frac_fov", "fov_rel",
              "hypo_frac_fov", "fixed_mask", "metric_sim", "metric_final", "bspline_used", "dice_brain",
              "brain_in_head", "flags", "mask_voxels", "mask_voxels_per_slice"]


def run_batch(input_dir, template_path, atlas_path, output_dir, label_desc=None):
    for sub in ("images_3d", "masks_3d", "masks_3d_flagged", "qc", "transforms", "errors", "ref_cache"):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    cfg = {k: v for k, v in globals().items()
           if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, type(None)))}
    cfg.update(simpleitk_version=sitk.Version_VersionString(), started=time.strftime("%Y-%m-%d %H:%M:%S"),
               template=template_path, atlas=atlas_path, input_dir=input_dir)
    with open(os.path.join(output_dir, f"run_config_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)

    cache_dir = os.path.join(output_dir, "ref_cache")
    key = reference_cache_key(template_path, atlas_path)
    build_reference_cache(template_path, atlas_path, cache_dir, key, label_desc)

    paths = sorted(glob.glob(os.path.join(input_dir, "**", "*.nii.gz"), recursive=True))
    names = [os.path.basename(p) for p in paths]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"{len(dupes)} duplicate file names would overwrite each other, e.g. {dupes[:3]}")
    todo = build_inventory(paths, os.path.join(output_dir, "inventory.csv"))
    if INVENTORY_ONLY:
        print("INVENTORY_ONLY is set: stopping before registration.")
        return

    log_path = os.path.join(output_dir, "registration_log.csv")
    done = set()
    if os.path.exists(log_path):
        with open(log_path, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("status") in ("ok", "flagged") or (row.get("status") == "error" and not RERUN_ERRORS):
                    done.add(row["subject"])
    todo = [p for p in todo if os.path.basename(p).replace(".nii.gz", "") not in done]
    print(f"\n{len(done)} already done, {len(todo)} to run with {N_WORKERS} workers x {THREADS_PER_WORKER} threads")

    new_log = not os.path.exists(log_path)
    counts = {"ok": 0, "flagged": 0, "error": 0}
    with open(log_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new_log:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker,
                                 initargs=(cache_dir, key)) as ex:
            futures = {ex.submit(_process_one, p, output_dir): p for p in todo}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing scans"):
                try:
                    info = fut.result()
                except Exception as e:
                    name = os.path.basename(futures[fut]).replace(".nii.gz", "")
                    info = dict(subject=name, status="error", flags=f"worker crashed: {type(e).__name__}")
                counts[info["status"]] = counts.get(info["status"], 0) + 1
                writer.writerow(info)
                fh.flush()

    print(f"\nDone: {counts['ok']} ok, {counts['flagged']} flagged, {counts['error']} errors "
          f"(tracebacks in {os.path.join(output_dir, 'errors')})")


if __name__ == "__main__":
    RAW_INPUTS_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii/multirat_nii"
    OUTPUT_CLEAN_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_masks"

    WHS_T2_TEMPLATE = "C:/Users/zaina/Segmentation project/U-Net/WHS_SD_rat_T2star_v1.01.nii.gz"
    WHS_LABEL_MAP = "C:/Users/zaina/Segmentation project/U-Net/WHS_SD_rat_atlas_v4.01.nii/WHS_SD_rat_atlas_v4.01.nii"

    run_batch(RAW_INPUTS_DIR, WHS_T2_TEMPLATE, WHS_LABEL_MAP, OUTPUT_CLEAN_DIR, WHS_LABEL_DESC)
