"""run_overnight.py - runs the training jobs one after another, each into its own folder."""
import sys
import time
import traceback

sys.path.insert(0, "C:/Users/zaina/Segmentation project/U-Net/clause_code")
import train_unet_2d_final as tu

SLICES_DIR = "C:/Users/zaina/Segmentation project/U-Net/maskslices_dedup"
RUNS_DIR = "C:/Users/zaina/Segmentation project/U-Net/unet_runs/"
JOBS = [
    ("B_clean_25d_v2",      dict(EXCLUDE_SUSPECTS=True,  USE_25D=True)),
    ("C_clean_2d",       dict(EXCLUDE_SUSPECTS=True,  USE_25D=False)),   # bonus, if time allows
]

for name, settings in JOBS:
    for k, v in settings.items():
        setattr(tu, k, v)
    t0 = time.time()
    print(f"\n===== {name} started {time.strftime('%H:%M')} =====", flush=True)
    try:
        tu.run(SLICES_DIR, RUNS_DIR + name)
    except Exception:
        traceback.print_exc()
    print(f"===== {name} finished after {(time.time() - t0) / 60:.0f} min =====", flush=True)
