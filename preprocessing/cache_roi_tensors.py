import os
import pandas as pd
import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRangePercentilesd,
    Resized,
    ToTensord,
)

from data_loaders.roi_transforms import DynamicAsymmetricUterusCropd

MASTER_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
MODELS_DIR = r"D:\FYP_Endometrioma_Project\models"
CACHE_DIR = r"D:\FYP_Endometrioma_Project\data\cached_rois"


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(MASTER_CSV)

    path_col = next(c for c in df.columns if "path" in c.lower())
    id_col = next(c for c in df.columns if "id" in c.lower())
    label_col = next(c for c in df.columns if "label" in c.lower())
    fold_col = next(c for c in df.columns if "fold" in c.lower())

    manifest_rows = []
    total_scans = len(df)

    for fold in range(5):
        seg_path = os.path.join(MODELS_DIR, f"uterus_segmentor_fold_{fold}.pth")
        if not os.path.exists(seg_path):
            raise FileNotFoundError(f"Missing fold segmentor: {seg_path}")

        fold_dir = os.path.join(CACHE_DIR, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        crop_transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            ScaleIntensityRangePercentilesd(
                keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
            ),
            DynamicAsymmetricUterusCropd(
                keys=["image"],
                segmentor_weights_path=seg_path,
                device=device,
            ),
            Resized(keys=["image"], spatial_size=(128, 128, 64)),
            ToTensord(keys=["image", "label"]),
        ])

        print(f"\n--- Caching Fold {fold} ROI Tensors using {seg_path} ---")
        for idx, (_, row) in enumerate(df.iterrows(), start=1):
            pid = str(row[id_col])
            split = "val" if int(row[fold_col]) == fold else "train"
            label_val = float(row[label_col])
            out_pt = os.path.join(fold_dir, f"{pid}.pt")

            if not os.path.exists(out_pt):
                sample = crop_transforms({"image": row[path_col], "label": label_val})
                torch.save(
                    {
                        "image": sample["image"].cpu().to(torch.float32),
                        "label": torch.tensor(label_val, dtype=torch.float32),
                        "patient_id": pid,
                        "fold": fold,
                        "split": split,
                    },
                    out_pt,
                )

            if idx % 25 == 0 or idx == total_scans:
                print(f"  Fold {fold}: {idx}/{total_scans} scans cached")

            manifest_rows.append({
                "Patient_ID": pid,
                "Fold": fold,
                "Split": split,
                "Consensus_Label": int(label_val),
                "Cached_ROI_Path": out_pt,
            })

    manifest_path = os.path.join(CACHE_DIR, "cached_roi_manifest.csv")
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    print(f"\nDone! Cached {len(manifest_rows)} fold-specific ROI tensors.")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()