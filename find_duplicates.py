"""
find_duplicates.py

Finds scans that are the same image saved under different names:
  exact     identical voxel data and voxel size (after reorienting to RAS)
  reg_twin  identical registration results (per-slice mask counts, metric, scale)
Near-identical images (correlation above NEAR_CORR on a coarse grid) are only
listed for review, not merged.

Writes duplicates.json:
  subject_alias  {subject: canonical subject}  -> all copies land in the same split
  drop_scans     [scan, ...]                   -> extra copies, left out of the data
  clusters       members, reasons and the copy that is kept
  review_pairs   near-identical pairs to check by eye

pip install numpy nibabel
"""
import csv
import glob
import hashlib
import json
import os
import re
from collections import defaultdict

import numpy as np
import nibabel as nib

RAW_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii/multirat_nii"
REG_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_masks"
LOG_CSV = os.path.join(REG_DIR, "registration_log.csv")
OUT_JSON = os.path.join(REG_DIR, "duplicates.json")
EXCLUDE_PATTERNS = ["bold", "func", "sbref"]
FP_SIZE = 24          # coarse grid per axis for the near-duplicate check
NEAR_CORR = 0.995


def subject_id(scan):
    m = re.match(r"(sub-[^_]+)", scan)
    return m.group(1) if m else scan


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def fingerprint(path):
    img = nib.as_closest_canonical(nib.load(path))
    a = np.asanyarray(img.dataobj).astype(np.float32).squeeze()
    if a.ndim != 3:
        return None
    zooms = tuple(float(z) for z in np.round(img.header.get_zooms()[:3], 3))
    exact = hashlib.md5(np.ascontiguousarray(a).tobytes() + repr(zooms).encode()).hexdigest()
    idx = [np.linspace(0, s - 1, FP_SIZE).round().astype(int) for s in a.shape]
    f = a[np.ix_(*idx)].ravel()
    return exact, (a.shape, zooms), (f - f.mean()) / (f.std() + 1e-8)


def read_log(path):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                rows[r["subject"]] = r          # later rows (reruns) win
    return rows


def main():
    paths = sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.nii.gz"), recursive=True))
    paths = [p for p in paths if not any(x in os.path.basename(p).lower() for x in EXCLUDE_PATTERNS)]
    edges = []                                   # (scan_a, scan_b, reason)
    by_hash, by_geom = defaultdict(list), defaultdict(list)

    for i, p in enumerate(paths, 1):
        name = os.path.basename(p)[: -len(".nii.gz")]
        try:
            fp = fingerprint(p)
        except Exception as e:
            print(f"  skipped {name}: {e}")
            continue
        if fp is not None:
            exact, geom, f = fp
            by_hash[exact].append(name)
            by_geom[geom].append((name, f))
        if i % 25 == 0 or i == len(paths):
            print(f"fingerprinted {i}/{len(paths)}")

    for names in by_hash.values():
        edges += [(names[0], n, "exact") for n in names[1:]]

    log = read_log(LOG_CSV)
    by_result = defaultdict(list)
    for name, r in log.items():
        if r.get("status") in ("ok", "flagged") and r.get("mask_voxels_per_slice"):
            by_result[(r["mask_voxels_per_slice"], r["metric_final"], r["scale_raw"])].append(name)
    for names in by_result.values():
        edges += [(names[0], n, "reg_twin") for n in names[1:]]

    uf = UnionFind()
    for a, b, _ in edges:
        uf.union(a, b)

    review = []
    for items in by_geom.values():
        if len(items) < 2:
            continue
        names = [n for n, _ in items]
        feats = np.stack([f for _, f in items])
        corr = feats @ feats.T / feats.shape[1]
        for i, j in zip(*np.where(np.triu(corr, 1) > NEAR_CORR)):
            if uf.find(names[i]) != uf.find(names[j]):
                review.append((names[i], names[j], round(float(corr[i, j]), 4)))

    members, reasons = defaultdict(set), defaultdict(set)
    for a, b, why in edges:
        root = uf.find(a)
        members[root] |= {a, b}
        reasons[root].add(why)

    rank = lambda n: (0 if log.get(n, {}).get("status") == "ok" else 1, n)   # keep an 'ok' copy if possible
    subj_uf, clusters, drop = UnionFind(), [], []
    for root, names in sorted(members.items()):
        names = sorted(names, key=rank)
        keep, copies = names[0], names[1:]
        drop += copies
        for n in copies:
            subj_uf.union(subject_id(keep), subject_id(n))
        clusters.append(dict(keep=keep, copies=copies, reasons=sorted(reasons[root])))
    alias = {s: subj_uf.find(s) for s in list(subj_uf.parent) if subj_uf.find(s) != s}

    print(f"\n{len(clusters)} groups of duplicates, {len(drop)} extra copies to leave out:")
    for c in clusters:
        print(f"  keep {c['keep']}  <-  {', '.join(c['copies'])}   ({' + '.join(c['reasons'])})")
    if review:
        print(f"\n{len(review)} near-identical pairs to check by eye (not merged):")
        for a, b, c in review:
            print(f"  {a}  ~  {b}   corr {c}")
    with open(OUT_JSON, "w") as fh:
        json.dump(dict(subject_alias=alias, drop_scans=sorted(drop), clusters=clusters,
                       review_pairs=review), fh, indent=1)
    print(f"\nWritten: {OUT_JSON}")


if __name__ == "__main__":
    main()
