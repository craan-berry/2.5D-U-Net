"""
duplicate_label_check.py

Uses images that were registered more than once to find registration failures.
- groups of 3+ copies: a copy that disagrees with the majority is a bad registration
- groups of 2 copies that disagree: one is wrong, which one is unknown
Writes duplicate_label_check.csv, updates duplicates.json so each group keeps the copy
that agrees best with the others (backup kept), and writes duplicate_label_suspects.json
(kept copies whose label could not be confirmed).
"""
import itertools
import json
import os
import shutil

import numpy as np
import nibabel as nib
import pandas as pd

REG_DIR = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_scans"
DUP_JSON = "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_masks/duplicates.json"
LOG_CSV = os.path.join(REG_DIR, "registration_log_all.csv")
SUSPECTS_CSV = os.path.join(REG_DIR, "label_suspects.csv")
MASK_ROOTS = [
    "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_scans",
    "C:/Users/zaina/Segmentation project/U-Net/raw_nii_masks/rat_full_masks",
]
MASK_DIRS = ["masks_3d", "masks_3d_flagged"]
AGREE = 0.95
UPDATE_KEEPERS = True


def load_mask(name):
    for root in MASK_ROOTS:
        for sub in MASK_DIRS:
            p = os.path.join(root, sub, f"{name}_mask.nii.gz")
            if os.path.exists(p):
                return np.asanyarray(nib.load(p).dataobj) > 0
    return None


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def main():
    dup = json.load(open(DUP_JSON))
    log = pd.read_csv(LOG_CSV).drop_duplicates("subject", keep="last").set_index("subject")
    sus = (pd.read_csv(SUSPECTS_CSV).set_index("subject")["reasons"].fillna("")
           if os.path.exists(SUSPECTS_CSV) else pd.Series(dtype=str))
    get = lambda n, col: log.at[n, col] if n in log.index and col in log.columns else np.nan

    rows, uncertain, new_clusters = [], [], []
    for c in dup["clusters"]:
        names = [c["keep"]] + c["copies"]
        masks = {n: load_mask(n) for n in names}
        if any(m is None for m in masks.values()) or len({m.shape for m in masks.values()}) > 1:
            print(f"  skipped group of {c['keep']}: mask missing or shapes differ")
            new_clusters.append(c)
            continue
        k = len(names)
        D = np.ones((k, k))
        for i, j in itertools.combinations(range(k), 2):
            D[i, j] = D[j, i] = dice(masks[names[i]], masks[names[j]])
        support = [int((D[i] >= AGREE).sum() - 1) for i in range(k)]      # other copies that agree
        mean_d = [float((D[i].sum() - 1) / (k - 1)) for i in range(k)]
        metric = [float(get(n, "metric_final")) if pd.notna(get(n, "metric_final")) else 0.0 for n in names]
        best = min(range(k), key=lambda i: (-support[i], -mean_d[i], metric[i]))
        majority = support[best] >= 1 and (k >= 3 or support[best] == k - 1)

        for i, n in enumerate(names):
            if not majority:
                status = "unresolved"
            elif i == best or D[i, best] >= AGREE:
                status = "agrees"
            else:
                status = "outlier"
            rows.append(dict(group=names[best], scan=n, copies=k, kept=(i == best), status=status,
                             agree_with=support[i], mean_dice_to_others=round(mean_d[i], 3),
                             metric_final=get(n, "metric_final"), scale=get(n, "scale"),
                             suspect_reasons=sus.get(n, "") if len(sus) else ""))
        if not majority:
            uncertain.append(names[best])
        new_clusters.append(dict(keep=names[best], copies=[n for n in names if n != names[best]],
                                 reasons=c["reasons"]))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REG_DIR, "duplicate_label_check.csv"), index=False)

    out = df[df.status == "outlier"]
    ok = df[df.status == "agrees"]
    print(f"\n{len(df)} copies in {len(new_clusters)} groups: {len(ok)} agree, "
          f"{len(out)} outliers (bad registrations), {int((df.status == 'unresolved').sum())} unresolved")
    print(f"metric_final median: agreeing {ok.metric_final.median():.3f}, outliers {out.metric_final.median():.3f}")
    if len(sus):
        caught = (out.suspect_reasons != "").sum()
        false_alarm = (ok.suspect_reasons != "").sum()
        print(f"label_suspects caught {caught}/{len(out)} outliers; "
              f"flagged {false_alarm}/{len(ok)} copies that agree (false alarms)")
    print("\nOutliers:")
    print(out[["scan", "group", "mean_dice_to_others", "metric_final", "scale", "suspect_reasons"]]
          .to_string(index=False))

    if UPDATE_KEEPERS:
        shutil.copy(DUP_JSON, DUP_JSON.replace(".json", "_backup.json"))
        dup["clusters"] = new_clusters
        dup["drop_scans"] = sorted(n for c in new_clusters for n in c["copies"])
        json.dump(dup, open(DUP_JSON, "w"), indent=1)
        print(f"\nUpdated keepers in {DUP_JSON} (backup saved)")
    json.dump(dict(suspect_scans=sorted(uncertain)),
              open(os.path.join(REG_DIR, "duplicate_label_suspects.json"), "w"), indent=1)
    print(f"{len(uncertain)} kept copies with unconfirmed labels -> duplicate_label_suspects.json")


if __name__ == "__main__":
    main()
