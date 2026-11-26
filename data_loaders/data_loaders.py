import pandas as pd
import torch
from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    ScaleIntensityRangePercentilesd,
    ScaleIntensityd,
    ToTensord
)

class EndoMRIDataset(Dataset):
    def __init__(self, csv_path, fold_idx=None, is_train=True):
        self.df = pd.read_csv(csv_path)
        
        # Filter for fold-based cross-validation
        if fold_idx is not None:
            if is_train:
                self.df = self.df[self.df["Cross_Val_Fold"] != fold_idx].reset_index(drop=True)
            else:
                self.df = self.df[self.df["Cross_Val_Fold"] == fold_idx].reset_index(drop=True)
                
        # Step 1: Dynamic Sequence Loading via master CSV fallback path
        self.data_dicts = [
            {"image": row["T2_Sequence_Path"], "label": row["Consensus_Label"]} 
            for _, row in self.df.iterrows()
        ]

        # Steps 2-4: Resampling, Normalization & Tensor Formatting
        self.transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),  # Formats shape to [1, D, H, W]
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),  # 1x1x1 mm isotropic voxel spacing
            ScaleIntensityRangePercentilesd(keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
            ScaleIntensityd(keys=["image"]),  # Min-max scaling [0, 1]
            ToTensord(keys=["image", "label"])
        ])

    def __len__(self):
        return len(self.data_dicts)

    def __getitem__(self, idx):
        batch = self.transforms(self.data_dicts[idx])
        img_tensor = batch["image"]
        label_tensor = torch.tensor(batch["label"], dtype=torch.float32)
        return img_tensor, label_tensor