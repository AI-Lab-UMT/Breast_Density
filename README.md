# Interpretable Breast Density Classification Using Four Histogram-Derived Markers and a Shallow Neural Network

Code and data for the article

> A. Shehu, K. Mati, R. Natowicz, *Breast Density Classification Using Four Interpretable Histogram-Derived Markers and a Shallow Neural Network* (revised version submitted to IEEE Access).

Breast density is a risk factor for breast cancer and lowers the sensitivity of mammography. The ACR BI-RADS atlas (5th edition) defines four density categories: **A** (almost entirely fatty), **B** (scattered areas of fibroglandular density), **C** (heterogeneously dense) and **D** (extremely dense). This repository shows that **four markers computed from the grey-level histogram**, combined by a **neural network with fewer than 150 parameters**, capture most of the dense/non-dense distinction, with markers that can be traced back to the BI-RADS wording.

Two tasks are addressed:

- **AB/CD**: non-dense (A or B) versus dense (C or D) breasts
- **A/B/C/D**: the four density categories

---

## Repository contents

| Path | Content |
|---|---|
| `Data_Extraction_V2.ipynb` | Preprocessing (ROI_1, ROI_2) and marker extraction from the DICOM images |
| `A_2.csv` … `D_2.csv` | Marker values per density category (Mammomat Inspiration, CC views); columns 0, 4, 19, 20 = M1, M2, M3, M4; column 22 = age |
| `Indipendence_of_Variables.ipynb` | Boxplots and pairwise tests between categories (first version) |
| `Model for Density clasification__ (AB-CD)_(A-B-CD)_(A-B-C-D).ipynb` | Image-level cross-validation of the first version (Keras) |
| `best_model_5fold_*.keras` | Networks of the image-level experiment |
| `analysis/` | **Revision**: patient-level protocol, comparators, statistics, HBM validation and all new tables and figures |
| `analysis/data/bimodality_in_polygon_metrics.csv` | HBM, Wang's BI, Sarle's coefficient, Hartigan's dip and ROI sizes computed in ROI_2 (same row order as `A_2.csv` … `D_2.csv` within each category) |
| `analysis/results/` | Results of the revision (JSON summaries) and figures |

The files of the first version (image-level notebooks, `*_2.csv`, `.keras` models) are unchanged.

---

## Data

| Dataset | Images used | Access |
|---|---|---|
| VinDr-Mammo, Siemens Mammomat Inspiration subset | 7,623 cranio-caudal (CC) images of 3,811 women (41 A, 635 B, 5,954 C, 993 D); patient-level analyses: 7,587 images of 3,793 women after excluding the 18 women whose breasts had different density categories | [PhysioNet](https://doi.org/10.13026/br2v-7517), data use agreement required |
| VinDr-Mammo, all four devices | all CC images | same |
| INbreast (Siemens MammoNovation) | retrained network, 61 test images | see the INbreast publication |

**The images are not redistributed here.** Only the computed marker values are provided.

---

## Image preprocessing

1. Linear rescaling of the whole DICOM image to 0–255 (image minimum → 0, maximum → 255).
2. Polarity: an image is inverted when the most frequent grey level of the column five pixels from the right border exceeds 250.
3. Burnt-in labels: a 700 × 700 corner window is cleared when all its pixels equal the window maximum; right breasts are mirrored.
4. **ROI_1**: bounding box of the largest 8-connected component of pixels with grey level > 1.
5. **ROI_2**: polygon joining the middle of the chest-wall side to five breast-boundary points (middle row, middle column, two intermediate rows); it excludes the skin line, fingers, the contralateral breast and most of the pectoral muscle.
6. Histogram of grey levels 1–255 inside ROI_2; all markers are computed from it.

---

## The four markers

Let *H* be the grey-level histogram of ROI_2 (grey levels 1–255).

- One-level quantization (L1 error) gives *Q₁* (the weighted median), which splits the grey levels into a **dark** range Dr = [1, Q₁] and a **bright** range Br = ]Q₁, 255].
- Two-level quantization (exhaustive search over all pairs, nearest-neighbour boundary) gives *Q₂* < *Q′₂*, which define a **very dark** range [1, Q₂] and a **very bright** range VBr = ]Q′₂, 255].
- *S_X* is the Shannon entropy (bits) of the histogram restricted to range *X*, renormalised within the range, empty bins skipped (not divided by log₂|X|).

| Marker | Definition | Mainly separates |
|---|---|---|
| **M1** Histogram bimodality (HBM) | (Δ₁ − Δ₂) / Δ₁, relative drop of the L1 quantization error from one to two levels | AB / CD |
| **M2** Heterogeneity of the bright range | S_Br | A / BCD, C / BD |
| **M3** Bright-to-dark heterogeneity ratio | S_Br / S_Dr | AD / BC |
| **M4** Very-bright-to-bright heterogeneity ratio | S_VBr / S_Br | AB / CD |

> **Note on M4.** In the extraction code, `bimodality()` returns `e2` in the position of `e3`, so the column `e4/e3` equals S_VBr / S_Br. This is the quantity used in all experiments and described in the article.

**What HBM measures.** HBM does not depend on the spread of the histogram, only on its shape: 0.307 for a Laplace distribution, 0.407 for any Gaussian, 0.50 for a uniform distribution. No unimodal histogram exceeded 0.505 in our simulations, and balanced two-mode mixtures exceed 0.5 when the modes are more than about 3σ apart. HBM is therefore a measure of two-cluster separability rather than a test of modality. On the mammograms it separates AB from CD much better than established bimodality statistics computed in the same regions (AUC 0.885, versus 0.705 for Sarle's coefficient, 0.695 for Hartigan's dip and 0.594 for Wang's BI).

![HBM scale](analysis/results/figures/hbm_scale.png)

---

## Classifier

<img width="1022" height="779" alt="model_architecture16" src="https://github.com/user-attachments/assets/caef1b7f-b6a1-4a4d-b704-a709ec636096" />

- Input: the 4 markers, standardised with the statistics of the training folds
- Hidden layer: 16 ReLU units
- Output: softmax with K = 2 (AB/CD) or K = 4 (A/B/C/D)
- Trainable parameters: 4·16 + 16 + 16K + K = **114** (AB/CD) and **148** (A/B/C/D)
- Training: Glorot-uniform initialization, Adam (learning rate 1e-3), focal loss (α = 0.46, γ = 2), 20 epochs, batch size 8, no early stopping, no class weighting

The first version used TensorFlow/Keras. For the revision, the network was re-implemented in NumPy (`analysis/mlp.py`, same architecture, initialization, optimizer, loss and schedule) so that hundreds of networks train in parallel. On the folds of the first version it reproduces the Keras results within 0.07 percentage points (`analysis/validate_image_level.py`).

---

## Evaluation protocols

- **Patient level (revision, all reported results).** 100 runs of five-fold cross-validation stratified by density and grouped by woman (`StratifiedGroupKFold`); both the partition and the initialization are re-drawn in every run, giving 100 × 5 = **500 models per task**. The scaler is fitted on the training folds only. Confidence intervals: patient-level bootstrap of the out-of-fold predictions.
- **Image level (first version, files unchanged).** `StratifiedKFold` (seed 42), the same five folds in 100 runs that differ only by the weight initialization (500 models per task). The scaler was fitted on the whole dataset, and the two breasts of a woman could fall in different folds.

**Patient grouping.** The analyses of `analysis/` group the two CC images of each woman. Since the marker files contain no patient identifier, the pairs are reconstructed in `analysis/load.py` from the order of the rows, the age and the similarity of the markers. The reconstruction gives exactly 3,793 women with concordant breasts, 36 images of 18 discordant women and one woman with three images, and no woman appears in both the training and the test folds of any of the 500 folds.

---

## Results (patient level, Mammomat Inspiration subset, 7,587 images)

Mean ± SD over the 500 models; 95% CI from the patient-level bootstrap.

| Task | Accuracy | Balanced acc. | AUC | MCC | Other |
|---|---|---|---|---|---|
| AB/CD | 94.32 ± 0.58 [93.7, 95.0] | 76.59 ± 3.30 | 94.91 ± 1.06 | 0.61 | Se (CD) 98.1, Sp (AB) 55.1 |
| A/B/C/D | 83.32 ± 0.89 [82.2, 84.3] | 48.73 ± 3.91 | 89.42 ± 1.79 | 0.48 | quadratic κ 0.52 |
| Majority class | 91.22 / 78.25 | 50 / 25 | 50 | 0 | |

- **Threshold (AB/CD).** With a threshold selected on the training folds (Youden), sensitivity 87.4% and specificity 88.4% on the test folds.
- **Per class (A/B/C/D).** Recall A 10.9%, B 53.6%, C 94.8%, D 35.6%: the four-category output is not reliable for the minority categories.
- **Comparators (same markers and folds).** For AB/CD the network had a higher AUC than logistic regression (94.9% versus 93.0%) and an RBF SVM (89.4%), and a similar AUC to random forest (94.2%) and gradient boosting (94.3%). A proportional-odds ordinal model fails because M2 and M3 are not monotonic in density.
- **Markers.** Every marker contributes for AB/CD (removing any one lowers the AUC by 1.0–2.8 points); for A/B/C/D, M1 adds nothing measurable once M2–M4 are present.
- **Calibration.** The focal-loss outputs are under-confident (ECE 11.3% for AB/CD); cross-fitted Platt scaling reduces the ECE to 0.4%.

![Confusion matrices](analysis/results/figures/confusion.png)
![ROC, precision-recall and reliability](analysis/results/figures/roc_pr_calib.png)

### Results of the first version (Keras, unchanged)

Mammomat Inspiration subset (7,623 CC images)

| Task | Level | Accuracy | AUC | F1 (weighted) | Sensitivity |
|---|---|---|---|---|---|
| AB/CD | Image | 94.25 ± 0.31 | 94.82 ± 0.52 | 93.86 ± 0.37 | 98.09 ± 0.52 |
| AB/CD | Patient | 94.52 ± 0.82 | 94.89 ± 1.07 | 94.11 ± 0.95 | 98.32 ± 0.52 |
| A/B/C/D | Image | 83.18 ± 1.14 | 89.57 ± 1.76 | 81.40 ± 1.33 | 83.18 ± 1.14 |
| A/B/C/D | Patient | 83.29 ± 1.29 | 89.17 ± 2.20 | 81.38 ± 1.53 | 83.29 ± 1.29 |

- **Image level:** `StratifiedKFold` (seed 42), the same five folds in 100 runs differing only by the weight initialization (500 models per task); scaler fitted on all images.
- **Patient level:** `StratifiedGroupKFold` grouped by woman, scaler fitted on the training folds, folds re-drawn in each of 10 repetitions (50 models per task); 7,587 images of 3,793 women (the 18 women with discordant breasts excluded).
- For AB/CD, sensitivity is the recall of C or D. For A/B/C/D, sensitivity is the support-weighted recall, which equals the accuracy by definition.
- The two levels differ by less than one standard deviation. The revision (table above) replaces both with a single patient-level protocol of 100 repetitions.

### All four VinDr-Mammo devices (image level, first version)

| Task | Accuracy | AUC | F1 (weighted) | Sensitivity |
|---|---|---|---|---|
| AB/CD | 91.63 ± 0.62 | 91.64 ± 0.88 | 90.68 ± 0.66 | 97.56 ± 0.85 |
| A/B/C/D | 80.20 ± 0.62 | 87.00 ± 1.26 | 78.09 ± 0.62 | – |

This experiment mixes devices across folds; it measures the effect of acquisition artefacts, not the performance on an unseen device.

### INbreast (network retrained on INbreast, 61 test images; exploratory)

| Task | Result |
|---|---|
| A/B/C/D | accuracy 68.9% (42/61), quadratically weighted κ = 0.67 |
| AB/CD (merged four-category predictions) | accuracy 86.9% (53/61), sensitivity 68.4% (13/19), specificity 95.2% (40/42) |

The marker definitions transfer to another device, but their values shift (histogram entropy depends strongly on the acquisition device), so the scaling, the threshold and, if needed, the weights must be recalibrated for a new scanner.

---

## Reproducing the results of the revision

```bash
pip install -r requirements.txt
bash analysis/run_all.sh        # about 45 min on 2 CPU cores
```

`run_all.sh` reads `A_2.csv` … `D_2.csv` from the repository root and `analysis/data/bimodality_in_polygon_metrics.csv`, and writes everything to `analysis/results/`:

| Script | Output |
|---|---|
| `validate_image_level.py` | NumPy network versus the Keras results on the folds of the first version |
| `exp_main.py`, `summarize_main.py` | Patient-level protocol (500 models per task): performance table, per-class metrics, confusion matrices, thresholds, permutation importance, bootstrap CIs |
| `calib.py` | Calibration and cross-fitted recalibration |
| `exp_compare.py`, `summarize_compare.py` | Comparators, imbalance strategies, all 15 marker subsets, M1 replaced by BI/SBC/dip, ROI size |
| `exp_nested.py` | Nested cross-validation of hidden units × epochs |
| `stats_markers.py` | Marker tests with GEE (within-woman correlation) and Holm correction, Cliff's δ, AUCs of bimodality statistics, ROI-size confounding |
| `hbm_synth.py` | HBM on 1,020 synthetic histograms, compared with Sarle, Wang, Hartigan and Otsu |
| `sims_misc.py` | HBM size sensitivity, entropy estimation bias, timings |
| `figs.py`, `fig_inbreast.py` | Figures |

Random seeds are fixed in the scripts; the JSON files in `analysis/results/` contain the values reported in the article.

---

## Limitations

- The markers were selected after inspecting the whole Mammomat Inspiration subset, so cross-validation assesses the classifier but not the choice of the markers.
- One acquisition device for the primary analysis; the all-device and INbreast experiments are exploratory and required retraining.
- Category A contains 40 images of 20 women at patient level; per-class estimates for A are unreliable.
- Only cranio-caudal views; the markers are global and ignore the spatial distribution of the fibroglandular tissue.
- INbreast labels follow the 4th edition of BI-RADS (percentage-based), VinDr-Mammo the 5th edition.

---

## Citation

If you use this code, please cite the article above (citation details will be added after publication).
