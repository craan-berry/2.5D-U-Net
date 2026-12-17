# Rat hypothalamus segmentation with a 2.5D U-Net

A small U-Net that segments the hypothalamus on coronal slices of T2-weighted rat MRI. It trains on a CPU, using labels made by registering the Waxholm Space rat atlas to each scan.

**Result:** mean Dice of 0.845 on 79 held-out scans with trusted labels, and 0.807 on all 87 test scans.

![Validation examples](images/preview_epoch050.png)
*Validation slices at epoch 50. Red = atlas label, green = prediction.*

## Pipeline

1. **Labels:** register the atlas to each scan and transfer its hypothalamus label.
2. **Slices:** crop coronal slices around the hypothalamus and resample them to a common size.
3. **Training:** train the U-Net and keep the epoch with the best validation Dice.
4. **Evaluation:** score each test scan in 3D, with the crop centred and shifted.

## Data

The anatomical scans come from public rat MRI datasets on OpenNeuro:

| Dataset | Accession | Licence |
|---|---|---|
| MultiRat_rest | [ds004114](https://doi.org/10.18112/openneuro.ds004114.v1.0.0) | See dataset page |
| StandardRat | [ds004116](https://doi.org/10.18112/openneuro.ds004116.v1.0.0) | CC0 |

After quality checks and removal of duplicates:

| Split | Subjects | Scans | Slices | Suspect scans |
|---|---|---|---|---|
| Train | 349 | 409 | 4,126 | 34 |
| Validation | 75 | 85 | 799 | 9 |
| Test | 75 | 87 | 886 | 8 |

Scans are split by subject. Subjects sharing duplicate images are treated as one, and only one copy of each duplicate is kept. A separate check found no near-identical scans in different splits.

Suspect scans are left out of training (375 scans used) and validation (76 used). They stay in the test set but are also reported separately.

### Labels

Each scan is bias-corrected (N4) and aligned to the Waxholm Space Sprague Dawley atlas v4.01 by translation search, rigid and similarity registration, then a B-spline step that is kept only if it improves the match. The label is atlas ID 48, "Hypothalamic region, unspecified", the atlas's only hypothalamic label. Scans that fail automatic registration checks are not used.

A label is marked **suspect** if either applies:

- Compared with scans from the same protocol, its registration scale differs by more than 0.06, its mask volume by more than 25%, or its image match is less than half as strong.
- The scan has duplicate copies whose labels do not agree well enough to confirm which is right.

These checks do not use U-Net predictions.

### Slices

- Intensities are clipped to the 0.5–99.5 percentiles and z-scored per scan.
- Slices cover the hypothalamus plus 1 mm at each end. Closely spaced slices are thinned to about 0.5 mm apart.
- Each crop is 14 × 14 mm, resampled to 112 × 112 pixels (0.125 mm per pixel).

## Model

- **Input:** three channels: the previous, current and next kept slice
- **Output:** hypothalamus probability for the current slice
- **Architecture:** U-Net with four downsampling steps, 16 to 256 channels, batch normalisation and about 1.9 M parameters

| Training setting | Value |
|---|---|
| Loss | Binary cross-entropy + soft Dice |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Schedule | Learning rate halved when validation Dice plateaus |
| Batch size | 32 |
| Epochs | Up to 50, early stopping after 8 without improvement |
| Augmentation | Shift up to 2.5 mm, rotation ±10°, zoom 0.9–1.1, left-right flip, simulated low resolution, intensity changes, noise |

At test time, predictions are averaged over the original and mirrored image, thresholded at 0.50 (chosen on validation), and reduced to the largest connected 3D region.

## Results

The best epoch was 47. Test crops were also shifted in-plane to check that the model does not rely on a centred hypothalamus.

| Crop shift | Trusted Dice, mean (median) | All-scan Dice, mean (median) | Median HD95, all scans |
|---|---|---|---|
| 0 mm | 0.845 (0.867) | 0.807 (0.862) | 0.52 mm |
| 1 mm | 0.846 (0.873) | 0.808 (0.863) | 0.50 mm |
| 2 mm | 0.847 (0.871) | 0.809 (0.862) | 0.51 mm |

HD95 is the 95th-percentile distance between the predicted and label surfaces.

Trusted Dice by in-plane voxel size, with no shift:

| Voxel size | Dice |
|---|---|
| Under 0.12 mm | 0.831 |
| 0.12–0.20 mm | 0.871 |
| 0.20 mm and over | 0.843 |

The four lowest-scoring test scans (Dice 0.00–0.28) are all marked suspect, and their QC images show misplaced atlas labels.

### Comparison of versions

Three versions were trained with the same data split and training settings:

| Run | Input | Suspects in training and validation | Best epoch |
|---|---|---|---|
| A | 2D | Included | 47 |
| **B (final)** | **2.5D** | **Excluded** | **47** |
| C | 2D | Excluded | 48 |

Test results at crop shifts of 0 / 1 / 2 mm:

| Run | Trusted Dice (79 scans) | All-scan Dice (87 scans) | Median HD95, all scans (mm) |
|---|---|---|---|
| A | 0.833 / 0.839 / 0.838 | 0.802 / 0.809 / 0.808 | 0.58 / 0.56 / 0.54 |
| **B** | **0.845 / 0.846 / 0.847** | **0.807 / 0.808 / 0.809** | **0.52 / 0.50 / 0.51** |
| C | 0.838 / 0.836 / 0.837 | 0.799 / 0.797 / 0.799 | 0.56 / 0.56 / 0.54 |

- **Effect of neighbouring slices (C vs B):** 2.5D input raised trusted Dice by 0.007–0.010 and lowered HD95 at every shift.
- **Effect of excluding suspects (A vs C):** there was no clear benefit. Trusted Dice changed by −0.002 to +0.005, and all-scan Dice fell by 0.003–0.012.
- **Combined effect (A vs B):** B had higher trusted Dice by 0.008–0.012, but all-scan Dice was almost the same. This comparison changes two things at once, so it cannot show which one caused the gain.

B was chosen as the final model. Its validation Dice after post-processing was marginally higher than C's (0.830 vs 0.828), and it also had the best trusted Dice and HD95 on the test set at every shift. The advantage of 2.5D input is therefore small: clearer on the test set than in validation, and based on one training run per version.

![Training loss and validation Dice for runs A, B and C](images/comparison_curves.png)
*Early epochs fall outside the plotted range. Validation Dice is directly comparable between B and C only, because run A's validation set also included the nine suspect scans.*

All three runs improved quickly for about 10 epochs, then levelled off, with no sustained drop in validation Dice that would suggest overfitting.

- **B and C** had nearly identical validation curves, peaking at 0.827 and 0.826. B reached a slightly lower training loss (0.157 vs 0.166).
- **A** had a higher training loss (about 0.19) and lower validation Dice (peak 0.788). This is expected when unreliable labels are included in both sets. On the trusted test scans, A and C performed about the same, so the gap in the curves does not mean A was a much weaker model.

## Limitations

- **The labels are not manual.** Dice measures agreement with atlas registration, not with an expert tracing.
- **It does not locate the hypothalamus.** Crop position and slice range come from the label, including for test scans. A new scan needs an approximate location first. The shift test covers in-plane error, not choosing the wrong slices.
- **A few doubtful labels remain.** Five scans rejected on visual review (four training, one validation) were left in by mistake. None are in the test set.
- **No external test set.** Training, validation and test scans were drawn from the same pooled datasets.

## Running it

```bash
pip install torch numpy scipy matplotlib nibabel pandas SimpleITK tqdm
```

Download the scans and the Waxholm atlas v4.01 with its T2* template. Paths are set inside each script. Replace `path/to/` with your own location before running. Then run in this order:

| Step | Script | Notes |
|---|---|---|
| 1 | `raw_nii_premask_clause.py` | Writes the images, masks and `registration_log.csv` |
| 2 | `find_duplicates.py` | Writes `duplicates.json` |
| 3 | `duplicate_label_check.py` | Keeps the best copy of each duplicate |
| 4 | `label_suspects.py` | Writes `label_suspects.json` |
| 5 | `make_hypothalamus_slices.py` | Writes the `.npz` splits and `metadata.json` |
| 6 | `run_overnight.py` | Trains and tests runs B and C. For run A, add a job with `EXCLUDE_SUSPECTS=False, USE_25D=False` |

`train_unet_2d_final.py` contains the model, but running it directly trains the **2D** version. For the final model, use `run_overnight.py` or set `USE_25D = True`.

A 50-epoch run took roughly 1.5–5 hours on 8 CPU threads.

### Outputs for each run

| File | Contents |
|---|---|
| `best_model.pt` | Weights from the best epoch |
| `run_settings.json`, `threshold.json` | Settings and chosen threshold |
| `history.csv`, `curves.png`, `preview_epoch*.png` | Training progress |
| `test_results_offset_*.csv` | Scores for each test scan |
| `test_summary.csv` | Overall test scores |

## References

- Grandjean, J. et al. A consensus protocol for functional connectivity analysis in the rat brain. *Nature Neuroscience* 26, 673–681 (2023). https://doi.org/10.1038/s41593-023-01286-8
- Waxholm Space atlas of the Sprague Dawley rat brain, v4.01. https://www.nitrc.org/projects/whs-sd-atlas
