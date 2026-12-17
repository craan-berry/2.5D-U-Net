"""
label_suspects.py

Flags scans whose registration-derived label is probably off, by comparing each
scan with the other scans of the same acquisition protocol (inventory.csv group):
  scale    final similarity scale far from the protocol median (label shrunk or inflated)
  volume   mask volume far from the protocol median
  metric   final MI much weaker than the protocol median
Writes label_suspects.csv (every scan, with reasons) and label_suspects.json.
Check the QC images of flagged scans before trusting the list.

pip install pandas numpy scipy
"""
import json
from pathlib import Path

import pandas as pd

REG_DIR = Path("C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_scans")
LOG_CSV = REG_DIR / "registration_log_all.csv"   # in label_suspects.py, where REG_DIR is a Path
INVENTORY_CSV = REG_DIR / "inventory.csv"
DUPLICATES_JSON = Path("C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_masks/duplicates.json")
TEST_RESULTS = None      # optional: path to a test_results csv, to see how flags relate to Dice
SCALE_TOL = 0.06         # |scale - protocol median| above this -> suspect
VOLUME_TOL = 0.25        # mask volume more than 25% off the protocol median -> suspect
METRIC_FRAC = 0.5        # MI weaker than half the protocol median -> suspect
MIN_GROUP = 4            # smaller protocol groups fall back to the plane median (no volume check)


def main():
    log = pd.read_csv(LOG_CSV).drop_duplicates("subject", keep="last")
    log = log[log["status"] == "ok"].copy()
    if DUPLICATES_JSON.exists():
        drop = set(json.load(open(DUPLICATES_JSON))["drop_scans"])
        log = log[~log["subject"].isin(drop)].copy()
    inv = pd.read_csv(INVENTORY_CSV, usecols=["subject", "group"])
    log = log.merge(inv, on="subject", how="left")
    log["group"] = log["group"].fillna("plane " + log["plane"].astype(str))
    for c in ("scale", "mask_voxels", "metric_final"):
        log[c] = pd.to_numeric(log[c], errors="coerce")

    by_group, by_plane = log.groupby("group"), log.groupby("plane")
    big = by_group["subject"].transform("size") >= MIN_GROUP
    ref_scale = by_group["scale"].transform("median").where(big, by_plane["scale"].transform("median"))
    ref_metric = by_group["metric_final"].transform("median").where(big, by_plane["metric_final"].transform("median"))
    ref_vol = by_group["mask_voxels"].transform("median").where(big)

    log["scale_vs_protocol"] = (log["scale"] - ref_scale).round(3)
    log["volume_vs_protocol"] = (log["mask_voxels"] / ref_vol).round(2)
    log["metric_vs_protocol"] = (log["metric_final"] / ref_metric).round(2)   # both negative: < 1 = weaker

    def reasons(r):
        out = []
        if abs(r.scale_vs_protocol) > SCALE_TOL:
            out.append(f"scale {r.scale_vs_protocol:+.2f}")
        if pd.notna(r.volume_vs_protocol) and abs(r.volume_vs_protocol - 1) > VOLUME_TOL:
            out.append(f"volume x{r.volume_vs_protocol:.2f}")
        if r.metric_vs_protocol < METRIC_FRAC:
            out.append(f"metric x{r.metric_vs_protocol:.2f}")
        return "; ".join(out)

    log["reasons"] = log.apply(reasons, axis=1)
    log["suspect"] = log["reasons"] != ""

    cols = ["subject", "group", "scale", "scale_vs_protocol", "mask_voxels", "volume_vs_protocol",
            "metric_final", "metric_vs_protocol", "reasons"]
    log[cols].to_csv(REG_DIR / "label_suspects.csv", index=False)
    sus = log[log["suspect"]]
    with open(REG_DIR / "label_suspects.json", "w") as fh:
        json.dump(dict(suspect_scans=sorted(sus["subject"]),
                       settings=dict(scale_tol=SCALE_TOL, volume_tol=VOLUME_TOL,
                                     metric_frac=METRIC_FRAC, min_group=MIN_GROUP)), fh, indent=1)

    print(f"{len(sus)} of {len(log)} scans flagged:")
    for r in sus.itertuples():
        print(f"  {r.subject:28s} {r.reasons:40s} QC: {REG_DIR / 'qc' / (r.subject + '_qc_zoom.png')}")

    if TEST_RESULTS:
        res = pd.read_csv(TEST_RESULTS).merge(
            log[["subject", "scale_vs_protocol", "metric_vs_protocol", "suspect"]],
            left_on="scan", right_on="subject", how="left")
        print(f"\nTest scans without a registration row: {int(res['suspect'].isna().sum())}")
        print(res[["dice", "rel_vol_diff_pct", "scale_vs_protocol", "metric_vs_protocol"]]
              .corr(method="spearman").round(2))
        for flag, grp in res.dropna(subset=["suspect"]).groupby("suspect"):
            print(f"  suspect={flag}: {len(grp)} scans, mean Dice {grp['dice'].mean():.3f}")


if __name__ == "__main__":
    main()
