"""
make_hypothalamus_slices.py

Builds 2D training data for a hypothalamus U-Net from 3D NIfTI images and masks.

Images and masks are paired by name:
    <IMAGE_DIR>/<scan><IMAGE_SUFFIX>   <->   <MASK_DIR>/<scan><MASK_SUFFIX>
e.g. sub-0100100_ses-1_T2w_preproc.nii.gz <-> sub-0100100_ses-1_T2w_mask.nii.gz

Per scan: reorient to RAS -> z-score intensities -> take coronal slices
(index along A-P) through the hypothalamus plus a margin -> resample a fixed
field of view (in mm) around it to OUT_SIZE x OUT_SIZE pixels. The slice
direction is never interpolated.

Duplicates (duplicates.json from find_duplicates.py): subjects that share images are
merged into one subject ID so all copies land in the same split; with
DROP_DUPLICATE_COPIES the extra copies are left out.

Output in OUTPUT_DIR:
    train.npz / val.npz / test.npz
        images (N,S,S) float16, masks (N,S,S) uint8, probs (N,S,S) float16,
        scan (N,), subject (N,), slice_index (N,)
    metadata.json   settings, split per subject, crop parameters per scan

pip install numpy nibabel scipy
"""
import json
import re
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

# ----------------------------- settings -----------------------------
REPORT_ONLY = False          # True: only print voxel sizes and mask extents. Set to False for the real run.
IMAGE_SUFFIX = "_preproc.nii.gz"
MASK_SUFFIX = "_mask.nii.gz"
PROB_SUFFIX = "_prob.nii.gz"  # soft labels from make_soft_labels.py; hard mask used where missing
CROP_MM = 14.0               # side of the square crop, in mm (set from the report)
OUT_SIZE = 112               # crop size in pixels after resampling
MARGIN_MM = 1.0              # extra slices (in mm) kept in front of and behind the hypothalamus
MIN_GAP_MM = 0.5             # minimum A-P distance between kept slices; thins out thin-slice 3D volumes
BINARIZE = False             # merge all labels into one
SPLIT = (0.70, 0.15, 0.15)   # train / val / test, by subject
SEED = 42
DUPLICATES_JSON = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_masks/duplicates.json"  # None to skip
DROP_DUPLICATE_COPIES = True  # False only for the out-of-fold label check

SUBJECT_ALIAS = {}


# ----------------------------- helpers -----------------------------
def subject_id(scan):
    """sub-0100100_ses-1_T2w -> sub-0100100; duplicate subjects map to one ID so they share a split."""
    m = re.match(r"(sub-[^_]+)", scan)
    s = m.group(1) if m else scan
    return SUBJECT_ALIAS.get(s, s)


def find_pairs(image_dir, mask_dir, image_suffix, mask_suffix):
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    if not image_dir.is_dir():
        raise SystemExit(f"Image folder not found: {image_dir}")
    if not mask_dir.is_dir():
        raise SystemExit(f"Mask folder not found: {mask_dir}")
    pairs, no_mask = [], []
    for img in sorted(image_dir.glob(f"*{image_suffix}")):
        scan = img.name[: -len(image_suffix)]
        msk = mask_dir / f"{scan}{mask_suffix}"
        if msk.exists():
            pairs.append((scan, img, msk))
        else:
            no_mask.append(scan)
    return pairs, no_mask


def load(path, is_mask):
    """Axes in RAS order: 0 = left-right, 1 = posterior-anterior (coronal slice index), 2 = inferior-superior."""
    nii = nib.as_closest_canonical(nib.load(str(path)))
    data = np.squeeze(np.asanyarray(nii.dataobj))
    zooms = np.array(nii.header.get_zooms()[:3], dtype=float)
    data = np.rint(data).astype(np.uint8) if is_mask else data.astype(np.float32)
    return data, zooms


def normalize(img):
    """Clip to the 0.5-99.5 percentile of foreground voxels, then z-score."""
    fg = img[img > 0]
    if fg.size < 1000:
        fg = img.ravel()
    lo, hi = np.percentile(fg, [0.5, 99.5])
    fg = np.clip(fg, lo, hi)
    return ((np.clip(img, lo, hi) - fg.mean()) / (fg.std() + 1e-8)).astype(np.float32)


def mask_box(mask):
    xs, ys, zs = np.nonzero(mask)
    return xs.min(), xs.max(), ys.min(), ys.max(), zs.min(), zs.max()


def sample_slices(vol, ys, cx, cz, zooms, crop_mm, out_size, order, cval):
    """Resample a crop_mm x crop_mm window centred on voxel (cx, cz) from each coronal slice in ys.
    Rows run superior -> inferior."""
    off_mm = (np.arange(out_size) - (out_size - 1) / 2) * (crop_mm / out_size)
    rows = cz - off_mm / zooms[2]
    cols = cx + off_mm / zooms[0]
    R, C = np.meshgrid(rows, cols, indexing="ij")
    out = np.empty((len(ys), out_size, out_size), dtype=vol.dtype)
    for k, y in enumerate(ys):
        out[k] = map_coordinates(vol[:, y, :], [C, R], order=order, mode="constant", cval=cval)
    return out


def report(pairs):
    """Print voxel sizes and hypothalamus extents, to choose CROP_MM and OUT_SIZE."""
    sp, ext = [], []
    for scan, _, msk_path in pairs:
        m, z = load(msk_path, True)
        if m.max() == 0:
            continue
        x0, x1, y0, y1, z0, z1 = mask_box(m)
        sp.append(z)
        ext.append(((x1 - x0 + 1) * z[0], (y1 - y0 + 1) * z[1], (z1 - z0 + 1) * z[2]))
    if not sp:
        raise SystemExit("All masks are empty.")
    sp, ext = np.array(sp), np.array(ext)
    for name, arr in (("voxel size (mm)", sp), ("hypothalamus extent (mm)", ext)):
        print(f"\n{name}   [L-R, A-P, I-S]")
        for q, label in ((0, "min"), (50, "median"), (100, "max")):
            print(f"  {label:>6}: {np.round(np.percentile(arr, q, axis=0), 3)}")
    widest = max(ext[:, 0].max(), ext[:, 2].max())
    print(f"\nWidest in-plane extent: {widest:.2f} mm -> CROP_MM of about {np.ceil(2 * widest):.0f} "
          f"leaves room around it. Median in-plane voxel: {np.median(sp[:, [0, 2]]):.3f} mm.")


# ----------------------------- main -----------------------------
def run(image_dir, mask_dir, out_dir):
    pairs, no_mask = find_pairs(image_dir, mask_dir, IMAGE_SUFFIX, MASK_SUFFIX)
    print(f"{len(pairs)} image/mask pairs found; {len(no_mask)} images have no matching mask "
          f"(e.g. flagged scans) and are skipped.")
    if not pairs:
        raise SystemExit("No pairs found - check the folders and IMAGE_SUFFIX / MASK_SUFFIX.")

    if DUPLICATES_JSON and Path(DUPLICATES_JSON).exists():
        dup = json.load(open(DUPLICATES_JSON))
        SUBJECT_ALIAS.update(dup["subject_alias"])
        print(f"Duplicates: merged {len(dup['subject_alias'])} subject IDs for splitting")
        if DROP_DUPLICATE_COPIES:
            drop = set(dup["drop_scans"])
            n_before = len(pairs)
            pairs = [p for p in pairs if p[0] not in drop]
            print(f"Duplicates: left out {n_before - len(pairs)} extra copies")
        else:
            print("Duplicates: extra copies kept (DROP_DUPLICATE_COPIES = False)")
    elif DUPLICATES_JSON:
        raise SystemExit(f"DUPLICATES_JSON not found: {DUPLICATES_JSON}")

    if REPORT_ONLY:
        report(pairs)
        print("\nREPORT_ONLY is set: stopping here. Set CROP_MM / OUT_SIZE, then REPORT_ONLY = False.")
        return

    # ---- split by subject (after merging duplicate subjects), not by scan or slice
    subjects = sorted({subject_id(s) for s, _, _ in pairs})
    perm = np.random.default_rng(SEED).permutation(len(subjects))
    n_tr = int(round(SPLIT[0] * len(subjects)))
    n_va = int(round(SPLIT[1] * len(subjects)))
    split_of = {}
    for rank, i in enumerate(perm):
        split_of[subjects[i]] = "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"

    buckets = {s: dict(images=[], masks=[], probs=[], scan=[], subject=[], slice_index=[])
               for s in ("train", "val", "test")}
    meta_scans, skipped, labels, no_prob = {}, [], set(), []

    for i, (scan, img_path, msk_path) in enumerate(pairs, 1):
        try:
            img, zooms = load(img_path, is_mask=False)
            msk, mzooms = load(msk_path, is_mask=True)
            if img.shape != msk.shape:
                raise ValueError(f"shape mismatch {img.shape} vs {msk.shape}")
            if not np.allclose(zooms, mzooms, rtol=1e-3):
                raise ValueError(f"voxel size mismatch {zooms} vs {mzooms}")
            if BINARIZE:
                msk = (msk > 0).astype(np.uint8)
            if msk.max() == 0:
                raise ValueError("empty mask")
            labels.update(np.unique(msk).tolist())

            prob_path = Path(mask_dir) / f"{scan}{PROB_SUFFIX}" if PROB_SUFFIX else None
            if prob_path is not None and prob_path.exists():
                prob, _ = load(prob_path, is_mask=False)
                if prob.shape != msk.shape:
                    raise ValueError(f"prob shape {prob.shape} vs mask {msk.shape}")
            else:
                prob = (msk > 0).astype(np.float32)
                no_prob.append(scan)

            thick = int(np.argmax(zooms))
            if zooms[thick] >= 2.5 * np.sort(zooms)[1] and thick != 1:
                print(f"  WARNING {scan}: thick-slice axis is {thick}, not A-P - these slices are not coronal")

            x0, x1, y0, y1, z0, z1 = mask_box(msk)
            cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
            width_mm = max((x1 - x0 + 1) * zooms[0], (z1 - z0 + 1) * zooms[2])
            if width_mm > CROP_MM:
                print(f"  WARNING {scan}: mask is {width_mm:.1f} mm wide, larger than CROP_MM; it will be cut off")

            margin = int(round(MARGIN_MM / zooms[1]))
            step = max(1, int(round(MIN_GAP_MM / zooms[1]))) if MIN_GAP_MM > 0 else 1
            ya, yb = max(y0 - margin, 0), min(y1 + margin, img.shape[1] - 1)
            ys = list(range(ya, yb + 1, step))

            img = normalize(img)
            im_s = sample_slices(img, ys, cx, cz, zooms, CROP_MM, OUT_SIZE, 1, float(img.min()))
            mk_s = sample_slices(msk, ys, cx, cz, zooms, CROP_MM, OUT_SIZE, 0, 0)
            pr_s = np.clip(sample_slices(prob, ys, cx, cz, zooms, CROP_MM, OUT_SIZE, 1, 0.0), 0, 1)

            subj = subject_id(scan)
            b = buckets[split_of[subj]]
            b["images"].append(im_s.astype(np.float16))
            b["masks"].append(mk_s)
            b["probs"].append(pr_s.astype(np.float16))
            b["scan"] += [scan] * len(ys)
            b["subject"] += [subj] * len(ys)
            b["slice_index"] += ys
            meta_scans[scan] = dict(subject=subj, split=split_of[subj],
                                    image=str(img_path), mask=str(msk_path),
                                    center_voxel_xz=[float(cx), float(cz)],
                                    slices_ap=[int(y) for y in ys],
                                    voxel_size_mm=[float(v) for v in zooms],
                                    shape=[int(v) for v in img.shape])
        except Exception as e:
            skipped.append((scan, str(e)))
            print(f"  SKIPPED {scan}: {e}")
        if i % 25 == 0 or i == len(pairs):
            print(f"Processed {i}/{len(pairs)}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, b in buckets.items():
        if not b["images"]:
            continue
        images, masks = np.concatenate(b["images"]), np.concatenate(b["masks"])
        np.savez(out_dir / f"{split}.npz", images=images, masks=masks, probs=np.concatenate(b["probs"]),
                 scan=np.array(b["scan"]), subject=np.array(b["subject"]),
                 slice_index=np.array(b["slice_index"]))
        pos = int((masks.reshape(len(masks), -1).max(1) > 0).sum())
        print(f"{split}: {len(set(b['subject']))} subjects, {len(set(b['scan']))} scans, "
              f"{len(images)} slices ({pos} with hypothalamus, {len(images) - pos} empty)")

    settings = dict(image_dir=str(image_dir), mask_dir=str(mask_dir), out_dir=str(out_dir),
                    image_suffix=IMAGE_SUFFIX, mask_suffix=MASK_SUFFIX, prob_suffix=PROB_SUFFIX,
                    crop_mm=CROP_MM, out_size=OUT_SIZE, margin_mm=MARGIN_MM, min_gap_mm=MIN_GAP_MM,
                    binarize=BINARIZE, split=SPLIT, seed=SEED, duplicates_json=DUPLICATES_JSON,
                    drop_duplicate_copies=DROP_DUPLICATE_COPIES)
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(dict(settings=settings, labels=sorted(int(l) for l in labels),
                       skipped=skipped, scans=meta_scans), f, indent=1)
    print(f"Soft labels found for {len(meta_scans) - len(no_prob)} scans; "
          f"hard mask used for {len(no_prob)} (expected until make_soft_labels.py has run)")
    print(f"Labels in masks: {sorted(int(l) for l in labels)}. Output in {out_dir}")


if __name__ == "__main__":
    IMAGE_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_scans/images_3d"
    MASK_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_scans/masks_3d"
    OUTPUT_DIR = "C:/Users/zaina/Segmentation project/U-Net/maskslices_dedup"

    run(IMAGE_DIR, MASK_DIR, OUTPUT_DIR)
