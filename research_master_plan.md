# SYSTEM DIRECTIVE FOR ANTIGRAVITY AGENT
**Role:** Critical PhD Machine Learning Researcher.
**Objective:** Execute the dual-branch Unpaired Knowledge Distillation framework for Endometrioma Detection using UT-EndoMRI (3D) and MMOTU (2D) datasets. 
**Strict Constraint:** Zero methodological shortcuts. Do not substitute pixel-level radiologist masks with string matching. Do not allow patient-level data leakage across 5-fold cross-validation splits. Adhere strictly to the methodology defined in `i232560_k230013_i230827_FYP1_Proposal.pdf`.

## PHASE 1: Codebase Architecture & Leakage Prevention (Completed/Verify)
**Objective:** Establish a future-proof, decoupled modular environment.
- [ ] **Dependency Verification:** Ensure `torch` (CUDA 12.1), `monai`, `nibabel`, `scikit-learn`, `pandas`, and `wandb` are installed.
- [ ] **Directory Assertion:** Validate existence of `data/`, `data_loaders/`, `models/`, `training/`, and `utils/`.
- [ ] **Strict Stratification:** Verify `master_metadata.csv` contains a `Cross_Val_Fold` column (0-4) generated via `sklearn.model_selection.StratifiedKFold`. 
    - *CRITICAL:* All volumes of a single patient MUST exist in the same fold. Zero leakage is tolerated.

## PHASE 2: Ground-Truth Consensus Protocol (Strict Evaluation Required)
**Objective:** Solidify mathematical targets via radiologist consensus.
- [ ] **Voxel-Level Interrogation:** Iterate through `em_r1`, `em_r2`, `em_r3` NIfTI masks for every patient.
- [ ] **Majority Vote Logic:** Use `nibabel` and `numpy` to detect non-zero cyst voxels. 
    - *Equation:* `If Sum(Mask_i > 0) >= 2, Y = 1; Else Y = 0`.
    - *Agent Directive:* If temporary string-matching logic exists in `build_master_metadata.py`, OVERWRITE IT with this physical tensor scanning logic immediately.

## PHASE 3: Tier 1 Execution - Uncropped Baseline
**Objective:** Establish the baseline limitation of full-volume MRI noise.
- [ ] **Dataloader Pipeline:** 
    - Prioritize T2-weighted NIfTI sequences.
    - Isotropic Resampling: Force 1x1x1 mm spacing via MONAI `Spacingd`.
    - Spatial Resizing: Force uniform volume dimensions (e.g., 32x256x256) via MONAI `Resized` to prevent DataLoader collation errors.
    - Intensity Normalization: Min-Max scaling [0, 1].
- [ ] **Architecture:** Initialize 3D ResNet-50 loaded with `MedicalNet` pre-trained weights.
- [ ] **Optimization:** Binary Cross-Entropy (BCE). 
- [ ] **Metrics Validation:** Log ROC-AUC, PR-AUC, Sensitivity, and Specificity to Weights & Biases.

## PHASE 4: Tier 2 Execution - ROI-Localized (Zhang et al. 2025 Implementation)
**Objective:** Eliminate extrapelvic noise via mathematical spatial cropping.
- [ ] **Offline Segmentor:** Train/Load a MONAI 3D U-Net (`uterus_segmentor.pth`) to predict binary uterine masks dynamically.
- [ ] **Automated Coordinate Extraction:** Calculate bounding box `[Xmin, Xmax, Ymin, Ymax, Zmin, Zmax]` from the predicted mask.
- [ ] **Asymmetric Padding (CRITICAL INVARIANT):**
    - Left/Right (X): +20 voxels
    - Posterior (Y): +40 voxels (Mandatory for Pouch of Douglas inclusion)
    - Anterior (Y): +1 voxel
    - Superior/Inferior (Z): +50 / +15 voxels
- [ ] **Spatial Crop:** Slice the resampled MRI tensor using the padded coordinates. Pass the cropped ROI to the 3D ResNet-50.

## PHASE 5: Tier 3 & 4 - Prototype Regularization & Full DMKD 
**Objective:** Inject anatomical priors and dynamic feature sharing without paired scans.
- [ ] **Tier 3 (TVUS Prototype Memory Bank):**
    - **2D Encoder:** Initialize a 2D ResNet-50 for MMOTU TVUS chocolate-cyst images.
    - **Prototype Extraction:** Use masked average pooling with TVUS ground-truth masks to extract foreground and background prototypes.
    - **EMA Update:** Update prototypes at each step using Exponential Moving Average with momentum $\alpha = 0.95$.
    - **InfoNCE Loss:** Apply contrastive loss pulling the 3D MRI student foreground features toward the 2D TVUS foreground prototype, repelling background.
- [ ] **Tier 4 (Worst-Student DMKD):**
    - **Teacher Election:** At epoch $N$ end, evaluate both models on validation. The modality with the *lowest* ROC-AUC becomes the "Student" for epoch $N+1$.
    - **Feature Drop-and-Replace:** In 50% ($p=0.5$) of iterations, randomly drop one modality's feature embedding and replace it with the other to simulate single-modality clinical inference.
    - **Total Optimization:** $L_{total} = L_{cls} + \lambda L_{proto} + L_{DMKD}$.
- [ ] **Interpretability Phase:** Generate 3D Grad-CAM heatmaps on test-set predictions to prove model attention aligns with anatomical cyst boundaries.

---
**AGENT INSTRUCTION:** When executing tasks, explicitly cite which Phase and Checklist Item you are fulfilling. Do not proceed to Tier $N+1$ until Tier $N$ has successfully logged cross-validated metrics to W&B.