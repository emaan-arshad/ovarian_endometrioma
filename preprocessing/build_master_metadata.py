import os
import glob
import pandas as pd
import numpy as np
import nibabel as nib
from sklearn.model_selection import StratifiedKFold

DATA_DIR = r"D:\FYP_Endometrioma_Project\data\UT-EndoMRI\UT-EndoMRI"
OUTPUT_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"


def build_metadata():
    print("Scanning UT-EndoMRI dataset with precise suffix matching...")
    dataset_records = []

    site_folders = [os.path.join(DATA_DIR, "D1_MHS"), os.path.join(DATA_DIR, "D2_TCPW")]

    for site in site_folders:
        if not os.path.exists(site):
            continue

        site_name = os.path.basename(site)
        patient_folders = [f.path for f in os.scandir(site) if f.is_dir()]

        for p_folder in patient_folders:
            patient_id = os.path.basename(p_folder)

            # Locate primary T2 sequence
            t2_files = glob.glob(os.path.join(p_folder, "*_T2.nii*"))
            if not t2_files:
                continue
            t2_path = t2_files[0]

            # Locate uterus mask for Tier 2 segmentor training
            ut_files = glob.glob(os.path.join(p_folder, "*_ut*.nii*"))
            mask_path = ut_files[0] if ut_files else ""

            consensus_label = 0

            if site_name == "D1_MHS":
                positive_votes = 0
                for rater_id in ["r1", "r2", "r3"]:
                    r_file = glob.glob(os.path.join(p_folder, f"*_em_{rater_id}*.nii*"))
                    if r_file:
                        try:
                            mask_data = nib.load(r_file[0]).get_fdata()
                            if np.any(mask_data > 0):
                                positive_votes += 1
                        except Exception:
                            pass
                if positive_votes >= 2:
                    consensus_label = 1

            elif site_name == "D2_TCPW":
                lesion_files = glob.glob(os.path.join(p_folder, "*_em.nii*")) + glob.glob(
                    os.path.join(p_folder, "*_cy.nii*")
                )
                if lesion_files:
                    try:
                        mask_data = nib.load(lesion_files[0]).get_fdata()
                        if np.any(mask_data > 0):
                            consensus_label = 1
                    except Exception:
                        pass

            dataset_records.append({
                "Patient_ID": patient_id,
                "Site": site_name,
                "T2_Sequence_Path": t2_path,
                "Uterus_Mask_Path": mask_path,
                "Consensus_Label": consensus_label,
            })

    df = pd.DataFrame(dataset_records)

    if df.empty:
        print("No valid NIfTI files found.")
        return

    positive_cases = df["Consensus_Label"].sum()
    print(f"Found {len(df)} patient records, including {positive_cases} genuine positive cases.")

    print("Generating strict 5-fold stratified splits...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    df["Cross_Val_Fold"] = -1

    for fold, (_, val_idx) in enumerate(skf.split(df, df["Consensus_Label"])):
        df.loc[val_idx, "Cross_Val_Fold"] = fold

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Success! Master metadata saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    build_metadata()