"""
train_unet_2d_final.py

Robust 2D U-Net (large random shifts, offset validation/test crops, left-right TTA,
largest-3D-component post-processing, threshold tuned on validation) plus:
 - EXCLUDE_SUSPECTS: scans in SUSPECTS_JSON are left out of training and validation
 - test results always mark suspect scans and report Dice on trusted labels separately,
   so runs with and without exclusion are compared on the same scans
 - USE_25D: previous / current / next kept slice as 3 input channels
 - uses {split}.npz when {split}_clean.npz is missing

pip install torch numpy scipy matplotlib
"""
import os
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, label as ndi_label
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCANS_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_scans"

# ----------------------------- settings -----------------------------
EVALUATE_ONLY = False
SUSPECTS_JSON = [SCANS_DIR + "/label_suspects.json", SCANS_DIR + "/duplicate_label_suspects.json"]
EXCLUDE_SUSPECTS = True   # False: train on all labels (suspects are still marked in test results)
USE_25D = False
BASE_CHANNELS = 16
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_SHIFT_PX = 20
ROT_DEG = 10
SCALE_RANGE = (0.9, 1.1)
P_LOWRES = 0.25
NOISE_STD = 0.05
VAL_OFFSET_MM = 1.0
TEST_OFFSETS_MM = (0.0, 1.0, 2.0)
TTA = True
POSTPROCESS = True
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
PREVIEW_EVERY = 5
SEED = 0
NUM_THREADS = 8


# ----------------------------- data -----------------------------
def neighbours(scans, sidx):
    """Index of the previous and next kept slice of the same scan (edge slices repeat themselves)."""
    order = np.lexsort((sidx, scans))
    prev, nxt = np.empty(len(sidx), np.int64), np.empty(len(sidx), np.int64)
    for s in np.unique(scans):
        idx = order[scans[order] == s]
        prev[idx] = np.r_[idx[0], idx[:-1]]
        nxt[idx] = np.r_[idx[1:], idx[-1]]
    return prev, nxt


def load_split(slices_dir, split, suspects=frozenset(), drop_suspects=False):
    p = Path(slices_dir) / f"{split}_clean.npz"
    if not p.exists():
        p = Path(slices_dir) / f"{split}.npz"
    d = np.load(p)
    scans = np.array([str(s) for s in d["scan"]])
    subjects = np.array([str(s) for s in d["subject"]])
    sidx = d["slice_index"].astype(int)
    x = torch.from_numpy(d["images"].astype(np.float32)).unsqueeze(1)
    if USE_25D:
        prev, nxt = neighbours(scans, sidx)
        x = torch.cat([x[torch.from_numpy(prev)], x, x[torch.from_numpy(nxt)]], 1)
    y = torch.from_numpy((d["masks"] > 0).astype(np.float32)).unsqueeze(1)
    if drop_suspects and suspects:
        keep = ~np.isin(scans, sorted(suspects))
        kt = torch.from_numpy(keep)
        x, y, scans, subjects, sidx = x[kt], y[kt], scans[keep], subjects[keep], sidx[keep]
    return x, y, scans, subjects, sidx


def offset_crops(x, y, scans, offset_mm, px_mm, seed):
    """Move every crop of a scan by offset_mm in one random direction (same direction for all its slices)."""
    if offset_mm == 0:
        return x, y
    rng = np.random.default_rng(seed)
    uniq = np.unique(scans)
    angle = dict(zip(uniq, rng.uniform(0, 2 * np.pi, len(uniq))))
    r = offset_mm / px_mm
    dx = torch.tensor([r * np.cos(angle[s]) for s in scans], dtype=torch.float32)
    dy = torch.tensor([r * np.sin(angle[s]) for s in scans], dtype=torch.float32)
    n, _, h, w = x.shape
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = dx * 2 / w
    theta[:, 1, 2] = dy * 2 / h
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    xs = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    ys = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return xs, ys


def augment(x, y):
    """Random affine (shift, rotation, zoom, L-R flip), simulated low resolution, intensity changes."""
    n, _, h, w = x.shape
    ang = torch.empty(n).uniform_(-ROT_DEG, ROT_DEG) * np.pi / 180
    sc = torch.empty(n).uniform_(*SCALE_RANGE)
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    tx = torch.empty(n).uniform_(-1, 1) * MAX_SHIFT_PX * 2 / w
    ty = torch.empty(n).uniform_(-1, 1) * MAX_SHIFT_PX * 2 / h
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)

    low = torch.rand(n) < P_LOWRES
    if low.any():
        x[low] = F.interpolate(F.avg_pool2d(x[low], 2), size=(h, w), mode="bilinear", align_corners=False)

    x = x * torch.empty(n, 1, 1, 1).uniform_(0.8, 1.2) + torch.empty(n, 1, 1, 1).uniform_(-0.2, 0.2)
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1).uniform_(0, NOISE_STD)
    return x, y


# ----------------------------- model -----------------------------
class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([Block(in_ch, ch[0])] + [Block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    dice = (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + (1 - dice)


@torch.no_grad()
def predict(model, x, tta=False, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        p = torch.sigmoid(model(xb))
        if tta:
            p = (p + torch.sigmoid(model(xb.flip(-1))).flip(-1)) / 2
        out.append(p)
    return torch.cat(out)[:, 0].numpy()


# ----------------------------- post-processing + metrics -----------------------------
def keep_largest(pred, scans, sidx):
    out = pred.copy()
    for s in np.unique(scans):
        idx = np.where(scans == s)[0]
        idx = idx[np.argsort(sidx[idx])]
        lab, n = ndi_label(pred[idx])
        if n > 1:
            sizes = np.bincount(lab.ravel())[1:]
            out[idx] = lab == (np.argmax(sizes) + 1)
    return out


def segment(prob, threshold, scans, sidx):
    pred = prob > threshold
    return keep_largest(pred, scans, sidx) if POSTPROCESS else pred


def dice_score(p, g):
    denom = p.sum() + g.sum()
    return 1.0 if denom == 0 else float(2 * (p & g).sum() / denom)


def mean_scan_dice(pred, gt, scans):
    return float(np.mean([dice_score(pred[scans == s], gt[scans == s]) for s in np.unique(scans)]))


def surface_points(mask3d, ap_mm, px_mm):
    pts = []
    for k in range(mask3d.shape[0]):
        m = mask3d[k]
        if m.any():
            r, c = np.nonzero(m & ~binary_erosion(m))
            pts.append(np.stack([np.full(len(r), ap_mm[k]), r * px_mm, c * px_mm], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def hd95(p, g, ap_mm, px_mm):
    a, b = surface_points(p, ap_mm, px_mm), surface_points(g, ap_mm, px_mm)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(max(np.percentile(cKDTree(b).query(a)[0], 95), np.percentile(cKDTree(a).query(b)[0], 95)))


# ----------------------------- outputs -----------------------------
def save_preview(model, x, y, idx, path, title):
    prob = predict(model, x[torch.as_tensor(idx)])
    mid = x.shape[1] // 2
    fig, axes = plt.subplots(1, len(idx), figsize=(2 * len(idx), 2.4))
    for ax, k in zip(np.atleast_1d(axes), range(len(idx))):
        ax.imshow(x[idx[k], mid].numpy(), cmap="gray")
        g, p = y[idx[k], 0].numpy() > 0.5, prob[k] > 0.5
        if g.any():
            ax.contour(g, [0.5], colors="r", linewidths=0.8)
        if p.any() and not p.all():
            ax.contour(p, [0.5], colors="lime", linewidths=0.8)
        ax.axis("off")
    fig.suptitle(f"{title}   red = label, green = prediction", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(ep, [h["train_loss"] for h in history], "b-")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="b")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_dice"] for h in history], "g-")
    ax2.set_ylabel(f"val Dice (offset {VAL_OFFSET_MM} mm)", color="g")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------- steps -----------------------------
def train(slices_dir, out_dir, px_mm, exclude):
    xtr, ytr, s_tr, _, _ = load_split(slices_dir, "train", exclude, True)
    xva, yva, sva, _, _ = load_split(slices_dir, "val", exclude, True)
    xva, yva = offset_crops(xva, yva, sva, VAL_OFFSET_MM, px_mm, seed=SEED + 1)
    gt_va = yva[:, 0].numpy() > 0.5
    print(f"train: {len(xtr)} slices / {len(np.unique(s_tr))} scans, val: {len(xva)} slices / "
          f"{len(np.unique(sva))} scans (offset {VAL_OFFSET_MM} mm); {len(exclude)} suspect scans excluded; "
          f"{xtr.shape[1]} input channel(s)", flush=True)

    model = UNet(xtr.shape[1], BASE_CHANNELS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)

    pos = np.where(gt_va.reshape(len(gt_va), -1).any(1))[0]
    preview_idx = np.random.default_rng(SEED).choice(pos, min(8, len(pos)), replace=False)

    best, wait, history = -1.0, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        t0, losses = time.time(), []
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            if len(b) < 2:
                continue
            xb, yb = augment(xtr[b], ytr[b])
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val_dice = mean_scan_dice(predict(model, xva) > 0.5, gt_va, sva)
        sched.step(val_dice)
        lr_now = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=round(float(np.mean(losses)), 4),
                            val_dice=round(val_dice, 4), lr=lr_now, seconds=round(time.time() - t0, 1)))
        improved = val_dice > best
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val Dice {val_dice:.4f}  "
              f"lr {lr_now:.1e}  {time.time() - t0:.0f}s" + ("  * saved" if improved else ""), flush=True)
        if improved:
            best, wait = val_dice, 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            wait += 1
        if PREVIEW_EVERY and epoch % PREVIEW_EVERY == 0:
            save_preview(model, xva, yva, preview_idx, out_dir / f"preview_epoch{epoch:03d}.png",
                         f"epoch {epoch}, val Dice {val_dice:.3f}")
        if wait >= PATIENCE:
            print(f"No improvement for {PATIENCE} epochs: stopping.")
            break

    with open(out_dir / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    save_curves(history, out_dir / "curves.png")
    print(f"Best validation Dice: {best:.4f}")


def tune_threshold(model, slices_dir, out_dir, px_mm, exclude):
    x, y, scans, _, sidx = load_split(slices_dir, "val", exclude, True)
    x, y = offset_crops(x, y, scans, VAL_OFFSET_MM, px_mm, seed=SEED + 1)
    gt = y[:, 0].numpy() > 0.5
    prob = predict(model, x, tta=TTA)
    best_t, best_d = 0.5, -1.0
    for t in THRESHOLDS:
        d = mean_scan_dice(segment(prob, t, scans, sidx), gt, scans)
        if d > best_d:
            best_t, best_d = float(t), d
    print(f"Threshold {best_t:.2f} (val Dice {best_d:.4f})")
    with open(out_dir / "threshold.json", "w") as fh:
        json.dump(dict(threshold=best_t, val_dice=best_d, tta=TTA, postprocess=POSTPROCESS,
                       val_offset_mm=VAL_OFFSET_MM), fh, indent=1)
    return best_t


def evaluate(model, slices_dir, out_dir, meta, threshold, suspects, split="test"):
    px_mm = meta["settings"]["crop_mm"] / meta["settings"]["out_size"]
    x0, y0, scans, subjects, sidx = load_split(slices_dir, split)
    groups = ((0, 0.12), (0.12, 0.2), (0.2, 1.0))
    summary = []
    print(f"\n{split}: {len(np.unique(scans))} scans "
          f"({len(set(np.unique(scans)) & suspects)} with suspect labels), threshold {threshold:.2f}")
    for off in TEST_OFFSETS_MM:
        x, y = offset_crops(x0, y0, scans, off, px_mm, seed=SEED + 2)
        pred = segment(predict(model, x, tta=TTA), threshold, scans, sidx)
        gt = y[:, 0].numpy() > 0.5

        rows = []
        for s in np.unique(scans):
            idx = np.where(scans == s)[0]
            idx = idx[np.argsort(sidx[idx])]
            p, g = pred[idx], gt[idx]
            vox = meta["scans"][s]["voxel_size_mm"]
            rows.append(dict(scan=s, subject=subjects[idx[0]], suspect=s in suspects,
                             dice=round(dice_score(p, g), 4),
                             hd95_mm=round(hd95(p, g, sidx[idx] * vox[1], px_mm), 3),
                             rel_vol_diff_pct=round(100 * (int(p.sum()) - int(g.sum())) / max(int(g.sum()), 1), 1),
                             inplane_voxel_mm=round(vox[0], 3), ap_spacing_mm=round(vox[1], 3)))
        rows.sort(key=lambda r: r["dice"])
        with open(out_dir / f"{split}_results_offset_{off:.1f}mm.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        d = np.array([r["dice"] for r in rows])
        h = np.array([r["hd95_mm"] for r in rows])
        res = np.array([r["inplane_voxel_mm"] for r in rows])
        trusted = np.array([not r["suspect"] for r in rows])
        entry = dict(offset_mm=off, mean_dice=round(d.mean(), 4), median_dice=round(float(np.median(d)), 4),
                     worst_dice=round(d.min(), 4), median_hd95_mm=round(float(np.nanmedian(h)), 3),
                     trusted_scans=int(trusted.sum()),
                     trusted_mean_dice=round(d[trusted].mean(), 4) if trusted.any() else "",
                     trusted_median_dice=round(float(np.median(d[trusted])), 4) if trusted.any() else "")
        for lo, hi in groups:
            sel = (res >= lo) & (res < hi) & trusted
            entry[f"trusted_dice_{lo:.2f}-{hi:.2f}mm"] = round(d[sel].mean(), 4) if sel.any() else ""
        summary.append(entry)
        print(f"  offset {off:.1f} mm: all {d.mean():.3f} (median {np.median(d):.3f})  |  "
              f"trusted labels ({trusted.sum()} scans) {entry['trusted_mean_dice']} "
              f"(median {entry['trusted_median_dice']})  |  HD95 median {np.nanmedian(h):.2f} mm", flush=True)

    with open(out_dir / f"{split}_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


def read_suspects(paths):
    out = set()
    for p in paths:
        if Path(p).exists():
            out |= set(json.load(open(p))["suspect_scans"])
        else:
            print(f"WARNING: suspect list not found: {p}")
    return out


def run(slices_dir, out_dir):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(NUM_THREADS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(Path(slices_dir) / "metadata.json"))
    px_mm = meta["settings"]["crop_mm"] / meta["settings"]["out_size"]
    suspects = read_suspects(SUSPECTS_JSON)
    exclude = suspects if EXCLUDE_SUSPECTS else set()
    settings = {k: v for k, v in globals().items()
                if k.isupper() and isinstance(v, (bool, int, float, str, list, tuple, type(None)))}
    with open(out_dir / "run_settings.json", "w") as fh:
        json.dump(dict(settings, slices_dir=str(slices_dir)), fh, indent=1)

    if not EVALUATE_ONLY:
        train(slices_dir, out_dir, px_mm, exclude)
    model = UNet(3 if USE_25D else 1, BASE_CHANNELS)
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location="cpu"))
    threshold = tune_threshold(model, slices_dir, out_dir, px_mm, exclude)
    evaluate(model, slices_dir, out_dir, meta, threshold, suspects, "test")


if __name__ == "__main__":
    run("C:/Users/zaina/Segmentation project/U-Net/maskslices_dedup",
        "C:/Users/zaina/Segmentation project/U-Net/unet_runs/test_run")
