# Unpaired Knowledge Distillation and ROI Localization for Non-Invasive Ovarian Endometrioma Diagnosis

> **Full Proposal Document:** [`i232560_k230013_i230827_FYP1_Proposal.pdf`](./i232560_k230013_i230827_FYP1_Proposal.pdf)  
> **Program:** BS in Artificial Intelligence — FAST National University of Computer and Emerging Sciences (Karachi Campus)  
> **Session:** Fall 2026 – Spring 2027 (FYP-I & FYP-II)

---

## 1. Abstract

Endometriosis affects an estimated 190 million women of reproductive age worldwide and remains persistently underdiagnosed due to reliance on invasive laparoscopy. While transvaginal ultrasound (TVUS) and pelvic magnetic resonance imaging (MRI) provide non-invasive alternatives, patients are rarely imaged with both modalities, creating an unpaired cross-modal learning challenge.

This repository implements a dual-branch, four-tier framework for automated binary classification of **ovarian endometrioma** from volumetric pelvic MRI:
1. **Tier 1 (Uncropped MRI Baseline):** Full-volume 3D ResNet-50 (MedicalNet) establishing baseline performance under extrapelvic background noise.
2. **Tier 2 (Uterus-Centered ROI Localization):** Fold-specific 3D U-Net uterine segmentation with asymmetric spatial padding (`+20 mm` L/R, `+40 mm` Posterior toward the Pouch of Douglas, `+1 mm` Anterior, `+50/+15 mm` Superior/Inferior) to isolate the posterior pelvic cavity.
3. **Tier 3 (TVUS Prototype Contrastive Regularization):** Population-level foreground and background prototypes extracted from 2D TVUS chocolate-cyst masks in the MMOTU dataset via masked average pooling, updated with Exponential Moving Average (`α = 0.95`), and aligned to the 3D MRI encoder via InfoNCE contrastive loss.
4. **Tier 4 (Worst-Student-Oriented DMKD):** Dynamic Mutual Knowledge Distillation paired with Random Feature Drop-and-Replace (`p = 0.5`) to enable robust single-modality MRI inference without paired patient scans.

---

## 2. Research Gaps Addressed

* **Knowledge Gap:** Extending unpaired cross-modal distillation and Worst-Student-Oriented DMKD from Pouch of Douglas (POD) obliteration to lateral, small-target **ovarian endometrioma** detection on public cohorts.
* **Methodological Gap:** Eliminating extrapelvic tissue saturation (bone, gluteal muscle, adipose tissue) in 3D pelvic MRI via automated uterus-centered ROI cropping while preserving anatomical geometry for cross-modal TVUS prototype alignment.
* **Validation Gap:** Enforcing strict **patient-level 5-fold stratified cross-validation** and $2/3$ multi-rater consensus ground truth (`em_r1`, `em_r2`, `em_r3`) with zero data leakage across preprocessing, segmentation, and classification stages.

---

## 3. Datasets & Preprocessing Protocol

| Dataset | Modality | Role in Pipeline | Standardization & Ground Truth |
| :--- | :--- | :--- | :--- |
| **UT-EndoMRI** | 3D Pelvic MRI (T2-weighted) | Primary volumetric classifier stream (`Tiers 1–4`) | `RAS` orientation, `1.0 × 1.0 × 1.0 mm` isotropic spacing, `0.5–99.5` percentile intensity clipping, $2/3$ majority-vote consensus across 3 radiologist masks (`em_r1`, `em_r2`, `em_r3`). |
| **MMOTU** | 2D Transvaginal Ultrasound (TVUS) | Unpaired anatomical prior (`Tiers 3–4`, 336 chocolate-cyst images) | Ground-truth lesion masks used for masked global average pooling into EMA foreground/background prototype memory banks (`α = 0.95`). |

---

## 4. Experimental Evaluation Matrix & Current Progress

Evaluated via **5-fold patient-stratified cross-validation** using **ROC-AUC**, **PR-AUC**, **Sensitivity**, and **Specificity**:

| Tier | Configuration | Status | 5-Fold Mean ROC-AUC | 5-Fold Mean PR-AUC | Sensitivity (@0.50 / Youden) | Specificity (@0.50 / Youden) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier 1** | Uncropped Full-Volume 3D ResNet-50 | Completed | `0.5193 ± 0.1746` | `0.4848 ± 0.1356` | `0.3444 ± 0.3103` | `0.6538 ± 0.2423` |
| **Tier 2** | Uterus-Centered ROI-Localized 3D ResNet-50 (`best.pth`) | Completed | **`0.7512 ± 0.1181`** | **`0.6555 ± 0.1623`** | **`0.5978` / `0.8689`** | **`0.6692` / `0.7264`** |
| **Tier 3** | ROI-Localized + MMOTU TVUS Prototype Bank + InfoNCE | Next (FYP-II) | — | — | — | — |
| **Tier 4** | Full Pipeline (+ Worst-Student DMKD + Feature Drop-Replace) | Planned (FYP-II) | — | — | — | — |

### Visual Documentation (`outputs/figures/`)
* `fig1_mri_consensus_and_cohort.png` — Multi-rater radiologist contours (`em_r1..r3`), $2/3$ majority consensus mask, and stratified 5-fold distribution.
* `fig2_segmentation_and_roi_effect.png` — Full pelvic MRI vs. fold-specific 3D U-Net uterine segmentation, asymmetric bounding box, and cropped ROI.
* `fig3_mmotu_tvus_and_crossmodal_priors.png` — MMOTU 2D TVUS chocolate-cyst frames and masks paired with unpaired 3D pelvic MRI ROI.
* `fig4_quantitative_ablation_and_cm.png` — Tier 1 vs. Tier 2 5-fold metric comparison, fold-by-fold ROC-AUC lift, and pooled confusion matrix.
* `fig5_5fold_roc_and_pr_curves.png` — 5-fold and pooled out-of-fold ROC and Precision-Recall curves.
* `fig6_gradcam_t1_vs_t2_and_failure.png` — Side-by-side 3D Grad-CAM comparison (Tier 1 vs. Tier 2) and Fold 2 lateral ovary margin error analysis.

---

## 5. Repository Structure

```text
FYP_Endometrioma_Project/
├── build_master_metadata.py          # 2/3 majority-vote consensus & 5-fold patient-stratified index
├── data_loaders/
│   ├── mri_dataset.py                # Leak-free fold-aware UT-EndoMRI dataset loader
│   └── roi_transforms.py             # DynamicAsymmetricUterusCropd using fold-specific 3D U-Net
├── models/
│   ├── models.py                     # MedicalNet 3D ResNet-50 backbone loader
│   └── encoder_wrapper.py            # Feature-exposing wrapper (logits, 2048-D embedding, 128-D projection)
├── preprocessing/
│   └── cache_roi_tensors.py          # Pre-caches leak-free [1, 128, 128, 64] ROI tensors per fold
├── training/
│   └── train_tier2.py                # 5-fold Tier 2 ROI-localized training with checkpoint resume & W&B
├── evaluation/
│   ├── eval_tier2_best.py            # Evaluates early-stopped tier2_fold_0..4_best.pth checkpoints
│   └── generate_all_fyp1_figures.py  # Generates 300 DPI publication figures for FYP-I report
├── outputs/
│   ├── results/                      # Saved 5-fold evaluation metric CSVs
│   └── figures/                      # Generated 300 DPI report figures
├── i232560_k230013_i230827_FYP1_Proposal.pdf
└── README.md