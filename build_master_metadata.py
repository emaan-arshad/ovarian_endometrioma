"""
build_master_metadata.py
========================
Generates master_metadata.csv for the UT-EndoMRI FYP pipeline.

Compliance:
  - PHASE 2 (Ground-Truth Consensus Protocol): Voxel-level interrogation of
    radiologist NIfTI masks with 2/3 majority vote for D1_MHS and single-rater
    non-zero voxel detection for D2_TCPW.
  - PHASE 1 (Leakage Prevention): Patient-stratified 5-fold cross-validation
    using StratifiedKFold (shuffle=True, random_state=42).

Author : FYP Team (i232560, k230013, i230827)
"""

import os
import glob
import numpy as np
import nibabel as nib
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# -----------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------
DATA_DIR = r"D:\FYP_Endometrioma_Project\data\UT-EndoMRI\UT-EndoMRI"
OUTPUT_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
N_FOLDS = 5
RANDOM_STATE = 42


# -----------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------
def _find_nifti(folder: str, pattern: str, exact_suffix: bool = False) -> str | None:
    """Return path to a .nii.gz file matching *pattern* (prefer .nii.gz over .nii).
    
    If exact_suffix=True, the pattern is treated as an exact filename suffix
    before the .nii/.nii.gz extension (e.g. '_T2' will NOT match '_T2FS').
    """
    if exact_suffix:
        # Try exact match first: *{pattern}.nii.gz
        gz_hits = glob.glob(os.path.join(folder, f"*{pattern}.nii.gz"))
        if gz_hits:
            return gz_hits[0]
        nii_hits = glob.glob(os.path.join(folder, f"*{pattern}.nii"))
        # Filter out .nii.gz files that also match .nii glob
        nii_hits = [f for f in nii_hits if not f.endswith('.nii.gz')]
        if nii_hits:
            return nii_hits[0]
        return None
    else:
        gz_hits = glob.glob(os.path.join(folder, f"*{pattern}*.nii.gz"))
        if gz_hits:
            return gz_hits[0]
        nii_hits = glob.glob(os.path.join(folder, f"*{pattern}*.nii"))
        if nii_hits:
            return nii_hits[0]
        return None


def _has_nonzero_voxels(nifti_path: str) -> bool:
    """Load a NIfTI mask and return True if *any* voxel is non-zero.

    This is the core voxel-level interrogation step mandated by the proposal.
    We do NOT rely on filename heuristics -- we physically read the array.
    """
    try:
        img = nib.load(nifti_path)
        data = img.get_fdata(dtype=np.float32)
        return bool(np.any(data > 0))
    except Exception as e:
        print(f"  [WARN] Could not load {nifti_path}: {e}")
        return False


# -----------------------------------------------------------------
# SITE D1 - MULTI-RATER 2/3 MAJORITY VOTE  (Phase 2 Compliance)
# -----------------------------------------------------------------
def _consensus_label_d1(patient_folder: str, patient_id: str) -> tuple[int, dict]:
    """
    Implement the exact proposal protocol for Site D1 (D1_MHS):
      1. Locate em_r1, em_r2, em_r3 NIfTI masks.
      2. For each mask that exists, load its voxel array and check for
         non-zero (lesion-present) voxels.
      3. Apply 2/3 majority vote:
         Y = 1 if at least 2 raters annotated non-zero lesion voxels.
         Y = 0 otherwise.

    Returns (consensus_label, rater_detail_dict).
    """
    rater_votes = {}
    for rater_id in ["r1", "r2", "r3"]:
        # Match pattern: {patient_id}_em_{rater_id}.nii.gz
        mask_path = _find_nifti(patient_folder, f"_em_{rater_id}")
        if mask_path is not None:
            has_lesion = _has_nonzero_voxels(mask_path)
            rater_votes[rater_id] = (mask_path, has_lesion)
        else:
            # Rater mask file does not exist -> that rater found no lesion
            rater_votes[rater_id] = (None, False)

    positive_count = sum(1 for _, has_lesion in rater_votes.values() if has_lesion)
    consensus = 1 if positive_count >= 2 else 0
    return consensus, rater_votes


# -----------------------------------------------------------------
# SITE D2 - SINGLE-RATER LESION DETECTION  (Phase 2 Compliance)
# -----------------------------------------------------------------
def _consensus_label_d2(patient_folder: str, patient_id: str) -> tuple[int, str | None]:
    """
    For Site D2 (D2_TCPW), a single rater produced the labels.
    Lesion masks use either the '_em' (endometrioma) or '_cy' (cyst)
    suffix with NO rater ID.

    Strategy:
      1. Look for {patient_id}_em.nii.gz -- endometrioma mask
      2. Look for {patient_id}_cy.nii.gz -- cyst mask
      3. If either exists AND contains non-zero voxels -> Y = 1.
    """
    for suffix in ["_em", "_cy"]:
        mask_path = _find_nifti(patient_folder, suffix, exact_suffix=True)
        if mask_path is not None and _has_nonzero_voxels(mask_path):
            return 1, mask_path
    return 0, None


# -----------------------------------------------------------------
# MAIN BUILDER
# -----------------------------------------------------------------
def build_metadata():
    print("=" * 72)
    print("UT-EndoMRI Master Metadata Builder (Proposal-Compliant)")
    print("=" * 72)

    if not os.path.exists(DATA_DIR):
        print(f"FATAL: Dataset root not found at {DATA_DIR}")
        return

    records = []
    site_map = {
        "D1_MHS": "D1_MHS",
        "D2_TCPW": "D2_TCPW",
    }

    for site_folder_name, site_label in site_map.items():
        site_path = os.path.join(DATA_DIR, site_folder_name)
        if not os.path.isdir(site_path):
            print(f"WARNING: Site directory missing -- {site_path}")
            continue

        patient_dirs = sorted(
            [d for d in os.scandir(site_path) if d.is_dir()],
            key=lambda d: d.name,
        )
        print(f"\n{'-' * 60}")
        print(f"Processing site: {site_label}  ({len(patient_dirs)} patients)")
        print(f"{'-' * 60}")

        for p_entry in patient_dirs:
            patient_id = p_entry.name
            p_folder = p_entry.path

            # -- T2-weighted MRI --
            # Prefer exact _T2 match; fall back to _T2FS if no pure T2 exists
            t2_path = _find_nifti(p_folder, "_T2", exact_suffix=True)
            if t2_path is None:
                # Fall back to T2FS (T2 fat-suppressed) -- still T2-weighted contrast
                t2_path = _find_nifti(p_folder, "_T2FS", exact_suffix=True)
            if t2_path is None:
                print(f"  [{patient_id}] SKIP -- no T2 or T2FS sequence found")
                continue

            # -- Uterus segmentation mask --
            # D1: multi-rater -> pick first available _ut_r{1,2,3}
            # D2: single-rater -> _ut (exact suffix to avoid matching _ut_r*)
            ut_path = None
            if site_label == "D1_MHS":
                for r in ["r1", "r2", "r3"]:
                    ut_path = _find_nifti(p_folder, f"_ut_{r}", exact_suffix=True)
                    if ut_path is not None:
                        break
            else:  # D2_TCPW
                ut_path = _find_nifti(p_folder, "_ut", exact_suffix=True)

            uterus_mask_path = ut_path if ut_path else ""

            # -- Consensus label --
            if site_label == "D1_MHS":
                consensus_label, rater_detail = _consensus_label_d1(p_folder, patient_id)
                rater_summary = "  ".join(
                    f"{r}: {'POS' if v else 'NEG'}" +
                    (f" ({os.path.basename(p)})" if p else " (no file)")
                    for r, (p, v) in rater_detail.items()
                )
                print(
                    f"  [{patient_id}] Label={consensus_label}  "
                    f"({rater_summary})"
                )
            else:  # D2_TCPW
                consensus_label, lesion_file = _consensus_label_d2(p_folder, patient_id)
                lesion_info = os.path.basename(lesion_file) if lesion_file else "none"
                print(
                    f"  [{patient_id}] Label={consensus_label}  "
                    f"(lesion file: {lesion_info})"
                )

            records.append({
                "Patient_ID": patient_id,
                "Site": site_label,
                "T2_Sequence_Path": t2_path,
                "Uterus_Mask_Path": uterus_mask_path,
                "Consensus_Label": consensus_label,
            })

    # -- Build DataFrame --
    df = pd.DataFrame(records)
    if df.empty:
        print("\nFATAL: No valid patient records found.")
        return

    # -----------------------------------------------------------------
    # PHASE 1: Patient-Stratified 5-Fold Cross-Validation
    # -----------------------------------------------------------------
    print(f"\n{'=' * 72}")
    print("Generating patient-stratified 5-fold cross-validation splits")
    print(f"{'=' * 72}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    df["Cross_Val_Fold"] = -1

    for fold_idx, (_, val_idx) in enumerate(
        skf.split(df["Patient_ID"], df["Consensus_Label"])
    ):
        df.loc[val_idx, "Cross_Val_Fold"] = fold_idx

    # -- Validate fold assignments --
    assert (df["Cross_Val_Fold"] >= 0).all(), "Some patients were not assigned a fold!"

    # -- Save --
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # -----------------------------------------------------------------
    # FINAL VALIDATION REPORT
    # -----------------------------------------------------------------
    print(f"\n{'=' * 72}")
    print("VALIDATION REPORT")
    print(f"{'=' * 72}")
    print(f"Total patient records:  {len(df)}")
    print(f"Sites represented:      {df['Site'].nunique()} -- {df['Site'].unique().tolist()}")
    print(f"\nOverall class distribution (Consensus_Label):")
    print(df["Consensus_Label"].value_counts().to_string())
    print(f"\nClass distribution by site:")
    print(df.groupby("Site")["Consensus_Label"].value_counts().unstack(fill_value=0).to_string())

    print(f"\nFold distribution:")
    fold_table = df.groupby("Cross_Val_Fold")["Consensus_Label"].value_counts().unstack(fill_value=0)
    fold_table.columns = [f"Class_{c}" for c in fold_table.columns]
    print(fold_table.to_string())

    # Verify no single-class folds
    for fold in range(N_FOLDS):
        fold_labels = df[df["Cross_Val_Fold"] == fold]["Consensus_Label"].unique()
        if len(fold_labels) < 2:
            print(f"\n  WARNING: Fold {fold} contains only class(es) {fold_labels}!")
            print(f"    -> This WILL cause NaN ROC-AUC. Consider adjusting the split.")
        else:
            print(f"  [OK] Fold {fold}: both classes present")

    print(f"\nOutput saved to: {OUTPUT_CSV}")
    print("=" * 72)


if __name__ == "__main__":
    build_metadata()
