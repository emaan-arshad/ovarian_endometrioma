import os
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ResampleToMatchd,
    ScaleIntensityRangePercentilesd,
    DivisiblePadd,
    ToTensord,
)

MASTER_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
MODELS_DIR = r"D:\FYP_Endometrioma_Project\models"


class SegmentorDataset(Dataset):
    def __init__(self, csv_path, fold_idx, is_train=True):
        df = pd.read_csv(csv_path, keep_default_na=False)
        # Keep only records with a valid ground-truth uterus mask
        df = df[df["Uterus_Mask_Path"].str.strip() != ""].reset_index(drop=True)

        if is_train:
            df = df[df["Cross_Val_Fold"] != fold_idx].reset_index(drop=True)
        else:
            df = df[df["Cross_Val_Fold"] == fold_idx].reset_index(drop=True)

        self.data_dicts = [
            {"image": row["T2_Sequence_Path"], "label": row["Uterus_Mask_Path"]}
            for _, row in df.iterrows()
        ]

        self.transforms = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            # Standardize orientation to RAS: X=Left->Right, Y=Posterior->Anterior, Z=Inferior->Superior
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            # Resample mask directly onto the exact 1x1x1mm voxel grid of the image
            ResampleToMatchd(keys=["label"], key_dst="image", mode="nearest"),
            ScaleIntensityRangePercentilesd(
                keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
            ),
            DivisiblePadd(keys=["image", "label"], k=16),
            ToTensord(keys=["image", "label"]),
        ])

    def __len__(self):
        return len(self.data_dicts)

    def __getitem__(self, idx):
        sample = self.transforms(self.data_dicts[idx])
        sample["label"] = (sample["label"] > 0).float()
        return sample


def train_unet_folds(epochs=20):
    os.makedirs(MODELS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training leak-free 3D U-Net Segmentors across 5 folds on {device}...")

    for fold in range(5):
        final_save_path = os.path.join(MODELS_DIR, f"uterus_segmentor_fold_{fold}.pth")
        temp_save_path = os.path.join(MODELS_DIR, f"uterus_segmentor_fold_{fold}_inprogress.pth")

        if os.path.exists(final_save_path):
            print(f"\n[Skip] Fold {fold} segmentor already completed: {final_save_path}")
            continue

        print(f"\n--- Training Segmentor for Fold {fold} (excluding Fold {fold} val scans) ---")
        train_ds = SegmentorDataset(MASTER_CSV, fold_idx=fold, is_train=True)
        val_ds = SegmentorDataset(MASTER_CSV, fold_idx=fold, is_train=False)

        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

        model = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            norm="instance",
        ).to(device)

        criterion = DiceCELoss(sigmoid=True)
        optimizer = optim.Adam(model.parameters(), lr=3e-4)

        best_val_loss = float("inf")

        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for batch in train_loader:
                imgs, masks = batch["image"].to(device), batch["label"].to(device)
                optimizer.zero_grad()
                preds = model(imgs)
                loss = criterion(preds, masks)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    imgs, masks = batch["image"].to(device), batch["label"].to(device)
                    preds = model(imgs)
                    val_loss += criterion(preds, masks).item()

            avg_train = train_loss / max(1, len(train_loader))
            avg_val = val_loss / max(1, len(val_loader))
            print(
                f"Fold {fold} | Epoch [{epoch+1}/{epochs}] | "
                f"Train DiceCE Loss: {avg_train:.4f} | Val DiceCE Loss: {avg_val:.4f}"
            )

            if avg_val <= best_val_loss:
                best_val_loss = avg_val
                torch.save(model.state_dict(), temp_save_path)

        os.replace(temp_save_path, final_save_path)
        print(f"Saved best Fold {fold} U-Net Segmentor to: {final_save_path}")


if __name__ == "__main__":
    train_unet_folds(epochs=20)