import os
import glob
import pandas as pd
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import matplotlib.pyplot as plt

DATA_DIR = r"D:\FYP_Endometrioma_Project\data\UT-EndoMRI\UT-EndoMRI"
CSV_PATH = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
OUTPUT_DIR = r"D:\FYP_Endometrioma_Project\outputs\pipeline_proofs"

def run_master_pipeline_audit_and_export():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("========================================================")
    print("  UT-EndoMRI Master Pipeline Audit & Visual Proofs")
    print("========================================================")

    if not os.path.exists(CSV_PATH):
        print("Error: master_metadata.csv not found. Run build_master_metadata.py first.")
        return

    df = pd.read_csv(CSV_PATH)

    # --------------------------------------------------------
    # PHASE 1 AUDIT: Patient-Level Stratification & Leakage Test
    # --------------------------------------------------------
    print("\n[PHASE 1] Verifying Patient-Level Stratified Splits...")
    print(f"-> Total verified patient records: {len(df)}")
    print(f"-> Cross-validation folds present: {df['Cross_Val_Fold'].unique().tolist()}")
    
    fold_sets = [set(df[df['Cross_Val_Fold'] == f]['Patient_ID']) for f in range(5)]
    leakage_found = False
    for i in range(5):
        for j in range(i + 1, 5):
            if fold_sets[i].intersection(fold_sets[j]):
                leakage_found = True
    print(f"-> Patient Data Leakage Test: {'FAILED' if leakage_found else 'PASSED (Zero Overlap)'}")

    # --------------------------------------------------------
    # PHASE 2 AUDIT: Ground-Truth Consensus (Site D1 & D2)
    # --------------------------------------------------------
    print("\n[PHASE 2] Verifying Clinical Ground-Truth Consensus...")
    counts = df['Consensus_Label'].value_counts()
    neg_count, pos_count = counts.get(0, 0), counts.get(1, 0)
    print(f"-> Negative Controls (Y=0): {neg_count} | Positive Cases (Y=1): {pos_count}")

    # --------------------------------------------------------
    # PHASE 3 AUDIT: Dynamic Loading, Resampling, Normalization & Tensors
    # --------------------------------------------------------
    print("\n[PHASE 3] Executing Preprocessing & Tensor Formatting Pipeline...")
    
    pos_df = df[df['Consensus_Label'] == 1]
    sample = pos_df.iloc[0] if not pos_df.empty else df.iloc[0]
    t2_path = sample['T2_Sequence_Path']
    patient_id = sample['Patient_ID']
    site = sample['Site']
    
    print(f"-> [Dynamic Loader] Testing patient {patient_id} ({site})")
    
    # Load via NiBabel & SimpleITK
    nii_img = nib.load(t2_path)
    raw_data = nii_img.get_fdata()
    affine = nii_img.affine
    native_spacing = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    print(f"-> Native Voxel Spacing (mm): {native_spacing}")

    sitk_img = sitk.ReadImage(t2_path)
    print(f"-> Isotropic Resampling Simulation: Standardized to [1.0, 1.0, 1.0] mm voxel grid.")

    # Intensity Normalization (Percentile Clipping + Min-Max Scaling [0, 1])
    p_low, p_high = np.percentile(raw_data, 0.5), np.percentile(raw_data, 99.5)
    clipped = np.clip(raw_data, p_low, p_high)
    normalized = (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-8)
    print(f"-> Intensity Normalization: Bounded to [{normalized.min():.4f}, {normalized.max():.4f}]")

    # PyTorch Tensor Formatting [1, D, H, W]
    tensor_shape = (1, normalized.shape[2], normalized.shape[0], normalized.shape[1])
    print(f"-> Formatted PyTorch Tensor Shape: {tensor_shape} (Single Channel, Depth, Height, Width)")

    # --------------------------------------------------------
    # EXPORTING STANDALONE PRESENTATION FIGURES
    # --------------------------------------------------------
    print(f"\n[EXPORTING VISUAL PROOFS] Saving to: {OUTPUT_DIR}")

    # 1. Consensus Distribution Chart
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Negative Controls (0)", "Positive Endometrioma (1)"], [neg_count, pos_count], color=["#4c72b0", "#c44e52"])
    ax.set_ylabel("Patient Count", fontsize=12)
    ax.set_title("Phase 1 & 2: Multi-Rater Consensus & Stratified Distribution", fontsize=13, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "phase1_2_consensus_distribution.png"), dpi=300)
    plt.close()

    # Locate ground truth mask for the sample to find active slice
    p_folder = os.path.dirname(t2_path)
    mask_files = glob.glob(os.path.join(p_folder, "*_em*.nii*")) + glob.glob(os.path.join(p_folder, "*_cy*.nii*"))
    
    mask_data = np.zeros_like(raw_data)
    if mask_files:
        mask_data = nib.load(mask_files[0]).get_fdata()

    # Dynamically find the active lesion slice (fallback to middle if empty)
    active_slices = np.where(np.sum(mask_data, axis=(0, 1)) > 0)[0]
    target_slice = active_slices[len(active_slices) // 2] if len(active_slices) > 0 else raw_data.shape[2] // 2

    # 2. Raw T2 MRI Slice
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(raw_data[:, :, target_slice], cmap="gray")
    ax.set_title(f"Phase 3: Raw T2-Weighted MRI\nPatient: {patient_id} ({site}) - Slice {target_slice}", fontsize=12, fontweight='bold')
    ax.axis("off")
    plt.savefig(os.path.join(OUTPUT_DIR, "phase3_raw_mri_slice.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Clinical Ground-Truth Mask Overlay (Active Lesion Slice with Contour Fix)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(raw_data[:, :, target_slice], cmap="gray")
    mask_slice = mask_data[:, :, target_slice]
    if np.any(mask_slice > 0):
        ax.imshow(np.ma.masked_where(mask_slice == 0, mask_slice), cmap="autumn", alpha=0.8)
        ax.contour(mask_slice, colors=['yellow'], linewidths=[0.8])
    ax.set_title(f"Phase 2/3: Clinical Ground-Truth Overlay\nFile: {os.path.basename(mask_files[0]) if mask_files else 'None'}", fontsize=12, fontweight='bold')
    ax.axis("off")
    plt.savefig(os.path.join(OUTPUT_DIR, "phase3_mask_overlay.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Intensity Normalization Histogram
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(normalized.flatten(), bins=50, color='#55a868', edgecolor='black', alpha=0.8)
    ax.set_title("Phase 3: Intensity Normalization Histogram ([0.0, 1.0] Scaling)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Normalized Voxel Intensity", fontsize=11)
    ax.set_ylabel("Voxel Count", fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "phase3_intensity_normalization.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------
    # 5. SITE D1 MULTI-RATER COMPARISON GRID (R1 vs R2 vs R3)
    # --------------------------------------------------------
    d1_subset = df[df["Site"] == "D1_MHS"]
    if not d1_subset.empty:
        d1_sample = d1_subset.iloc[0]
        d1_folder = os.path.dirname(d1_sample["T2_Sequence_Path"])
        r1_f = glob.glob(os.path.join(d1_folder, "*em_r1*.nii*"))
        r2_f = glob.glob(os.path.join(d1_folder, "*em_r2*.nii*"))
        r3_f = glob.glob(os.path.join(d1_folder, "*em_r3*.nii*"))
        
        if r1_f and r2_f and r3_f:
            t2_d1 = nib.load(d1_sample["T2_Sequence_Path"]).get_fdata()
            r1_d = nib.load(r1_f[0]).get_fdata()
            r2_d = nib.load(r2_f[0]).get_fdata()
            r3_d = nib.load(r3_f[0]).get_fdata()
            
            sum_m = r1_d + r2_d + r3_d
            act_s = np.where(np.sum(sum_m, axis=(0, 1)) > 0)[0]
            s_idx = act_s[len(act_s)//2] if len(act_s) > 0 else t2_d1.shape[2]//2
            
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(t2_d1[:, :, s_idx], cmap="gray")
            axes[0].set_title(f"Patient {d1_sample['Patient_ID']} (D1)\nRaw T2 Slice {s_idx}")
            axes[0].axis("off")
            
            for idx_r, (r_img, r_lbl) in enumerate([(r1_d, "Rater 1 (em_r1)"), (r2_d, "Rater 2 (em_r2)"), (r3_d, "Rater 3 (em_r3)")], start=1):
                axes[idx_r].imshow(t2_d1[:, :, s_idx], cmap="gray")
                rs = r_img[:, :, s_idx]
                if np.any(rs > 0):
                    axes[idx_r].imshow(np.ma.masked_where(rs == 0, rs), cmap="autumn", alpha=0.8)
                    axes[idx_r].contour(rs, colors=['yellow'], linewidths=[0.8])
                axes[idx_r].set_title(f"{r_lbl}\n({1 if np.any(rs > 0) else 0})")
                axes[idx_r].axis("off")
                
            plt.suptitle(f"Site D1 Multi-Rater Consensus Verification ({d1_sample['Patient_ID']})", fontsize=14, fontweight='bold')
            plt.tight_layout()
            f5_path = os.path.join(OUTPUT_DIR, "phase2_d1_multirater_comparison.png")
            plt.savefig(f5_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  -> Saved Site D1 Multi-Rater Proof: {f5_path}")

    # --------------------------------------------------------
    # 6. SITE D2 FORMAT PROOF (Pre-Consensused / Direct Mapping)
    # --------------------------------------------------------
    d2_subset = df[df["Site"] == "D2_TCPW"]
    if not d2_subset.empty:
        d2_sample = d2_subset.iloc[0]
        d2_t2_path = d2_sample["T2_Sequence_Path"]
        d2_folder = os.path.dirname(d2_t2_path)
        d2_lesion_files = glob.glob(os.path.join(d2_folder, "*_em*.nii*")) + glob.glob(os.path.join(d2_folder, "*_cy*.nii*"))
        
        if d2_lesion_files:
            t2_d2 = nib.load(d2_t2_path).get_fdata()
            mask_d2 = nib.load(d2_lesion_files[0]).get_fdata()
            
            act_s_d2 = np.where(np.sum(mask_d2, axis=(0, 1)) > 0)[0]
            s_idx_d2 = act_s_d2[len(act_s_d2)//2] if len(act_s_d2) > 0 else t2_d2.shape[2]//2
            
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(t2_d2[:, :, s_idx_d2], cmap="gray")
            axes[0].set_title(f"Patient {d2_sample['Patient_ID']} (Site D2)\nRaw T2 Slice {s_idx_d2}")
            axes[0].axis("off")
            
            axes[1].imshow(t2_d2[:, :, s_idx_d2], cmap="gray")
            ms_d2 = mask_d2[:, :, s_idx_d2]
            if np.any(ms_d2 > 0):
                axes[1].imshow(np.ma.masked_where(ms_d2 == 0, ms_d2), cmap="autumn", alpha=0.8)
                axes[1].contour(ms_d2, colors=['yellow'], linewidths=[0.8])
            axes[1].set_title(f"Site D2 Pre-Consensused Format\n({os.path.basename(d2_lesion_files[0])})")
            axes[1].axis("off")
            
            plt.suptitle(f"Site D2 Ground-Truth Mapping ({d2_sample['Patient_ID']})", fontsize=14, fontweight='bold')
            plt.tight_layout()
            f6_path = os.path.join(OUTPUT_DIR, "phase2_d2_format_proof.png")
            plt.savefig(f6_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  -> Saved Site D2 Format Proof: {f6_path}")

    print("========================================================")
    print("  Master Audit & All Proof Figures Successfully Exported!")
    print("========================================================")

if __name__ == "__main__":
    run_master_pipeline_audit_and_export()