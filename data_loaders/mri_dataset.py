import pandas as pd
import torch
from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    Resized,
    ScaleIntensityRangePercentilesd,
    ToTensord,
)


class EndoMRIDataset(Dataset):
    def __init__(self, csv_path, fold_idx=None, is_train=True, transforms=None):
        self.df = pd.read_csv(csv_path)

        if fold_idx is not None:
            if is_train:
                self.df = self.df[self.df["Cross_Val_Fold"] != fold_idx].reset_index(drop=True)
            else:
                self.df = self.df[self.df["Cross_Val_Fold"] == fold_idx].reset_index(drop=True)

        self.data_dicts = [
            {"image": row["T2_Sequence_Path"], "label": float(row["Consensus_Label"])}
            for _, row in self.df.iterrows()
        ]

        if transforms is not None:
            self.transforms = transforms
        else:
            # Default Tier 1 full-volume transform pipeline
            self.transforms = Compose([
                LoadImaged(keys=["image"]),
                EnsureChannelFirstd(keys=["image"]),
                Orientationd(keys=["image"], axcodes="RAS"),
                Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
                Resized(keys=["image"], spatial_size=(256, 256, 32)),
                ScaleIntensityRangePercentilesd(
                    keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
                ),
                ToTensord(keys=["image", "label"]),
            ])

    def __len__(self):
        return len(self.data_dicts)

    def __getitem__(self, idx):
        batch = self.transforms(self.data_dicts[idx])
        img_tensor = batch["image"]
        label = batch["label"]
        if isinstance(label, torch.Tensor):
            label_tensor = label.detach().clone().to(torch.float32)
        else:
            label_tensor = torch.tensor(label, dtype=torch.float32)
        return img_tensor, label_tensor