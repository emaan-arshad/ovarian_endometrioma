import os
import glob
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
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

from data_loaders.mri_dataset import EndoMRIDataset
from data_loaders.roi_transforms import DynamicAsymmetricUterusCropd
from models.models import get_medicalnet_resnet50

MASTER_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
WEIGHTS_PATH = r"D:\FYP_Endometrioma_Project\models\resnet_50_23dataset.pth"
MODELS_DIR = r"D:\FYP_Endometrioma_Project\models"
CHECKPOINT_DIR = r"D:\FYP_Endometrioma_Project\outputs\checkpoints"
TOTAL_EPOCHS = 30


def calculate_metrics(y_true, y_pred_probs):
    y_pred_binary = (y_pred_probs >= 0.5).astype(int)

    try:
        roc_auc = roc_auc_score(y_true, y_pred_probs)
    except ValueError:
        roc_auc = 0.5

    try:
        pr_auc = average_precision_score(y_true, y_pred_probs)
    except ValueError:
        pr_auc = 0.0

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return roc_auc, pr_auc, sensitivity, specificity


def find_latest_checkpoint(fold):
    """Finds the highest completed epoch checkpoint for a given fold if training was interrupted."""
    pattern = os.path.join(CHECKPOINT_DIR, f"tier2_fold_{fold}_epoch_*.pth")
    files = glob.glob(pattern)
    if not files:
        return None, 0

    latest_file = None
    max_epoch = 0
    for f in files:
        match = re.search(rf"tier2_fold_{fold}_epoch_(\d+)\.pth$", f)
        if match:
            ep = int(match.group(1))
            if ep > max_epoch:
                max_epoch = ep
                latest_file = f
    return latest_file, max_epoch


def run_tier2_cross_validation():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Tier 2 (5-Fold ROI-Localized) on Device: {device}")

    for fold in range(5):
        latest_ckpt, completed_epochs = find_latest_checkpoint(fold)

        if completed_epochs >= TOTAL_EPOCHS:
            print(f"\n[Skip] Fold {fold} already completed all {TOTAL_EPOCHS} epochs.")
            continue

        print(f"\n=================== STARTING FOLD {fold} ===================")

        segmentor_weights_path = os.path.join(MODELS_DIR, f"uterus_segmentor_fold_{fold}.pth")
        if not os.path.exists(segmentor_weights_path):
            raise FileNotFoundError(
                f"Missing fold segmentor weights: {segmentor_weights_path}. Run train_segmentor.py first."
            )

        wandb.init(
            project="FYP_Endometrioma_Detection",
            name=f"Tier2_ROI_Fold_{fold}",
            config={
                "tier": 2,
                "fold": fold,
                "lr": 1e-4,
                "epochs": TOTAL_EPOCHS,
                "batch_size": 2,
                "roi_size": (128, 128, 64),
            },
            resume="allow",
            reinit=True,
        )

        roi_transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
            ScaleIntensityRangePercentilesd(
                keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
            ),
            DynamicAsymmetricUterusCropd(
                keys=["image"],
                segmentor_weights_path=segmentor_weights_path,
                device=device,
            ),
            Resized(keys=["image"], spatial_size=(128, 128, 64)),
            ToTensord(keys=["image", "label"]),
        ])

        train_dataset = EndoMRIDataset(
            MASTER_CSV, fold_idx=fold, is_train=True, transforms=roi_transforms
        )
        val_dataset = EndoMRIDataset(
            MASTER_CSV, fold_idx=fold, is_train=False, transforms=roi_transforms
        )

        train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

        model = get_medicalnet_resnet50(WEIGHTS_PATH).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

        start_epoch = 0
        best_val_auc = -1.0
        best_model_path = os.path.join(CHECKPOINT_DIR, f"tier2_fold_{fold}_best.pth")

        # Resume from latest epoch checkpoint if interrupted earlier
        if latest_ckpt is not None:
            ckpt = torch.load(latest_ckpt, map_location=device)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_epoch = ckpt["epoch"]
                best_val_auc = ckpt.get("best_val_auc", -1.0)
            else:
                model.load_state_dict(ckpt)
                start_epoch = completed_epochs
            print(f"[Resume] Fold {fold} resuming from Epoch {start_epoch + 1}/{TOTAL_EPOCHS} (loaded {latest_ckpt})")

        for epoch in range(start_epoch, TOTAL_EPOCHS):
            model.train()
            train_loss = 0.0

            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device).unsqueeze(1)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            model.eval()
            val_loss = 0.0
            all_labels = []
            all_probs = []

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device).unsqueeze(1)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

                    probs = torch.sigmoid(outputs).cpu().numpy()
                    all_probs.extend(probs)
                    all_labels.extend(labels.cpu().numpy())

            all_labels = np.array(all_labels).flatten()
            all_probs = np.array(all_probs).flatten()

            roc_auc, pr_auc, sens, spec = calculate_metrics(all_labels, all_probs)

            if roc_auc > best_val_auc:
                best_val_auc = roc_auc
                torch.save(model.state_dict(), best_model_path)

            # Save epoch-wise checkpoint matching Tier 1 naming convention
            epoch_ckpt_path = os.path.join(CHECKPOINT_DIR, f"tier2_fold_{fold}_epoch_{epoch + 1}.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "fold": fold,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_auc": best_val_auc,
                },
                epoch_ckpt_path,
            )

            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss / max(1, len(train_loader)),
                "val_loss": val_loss / max(1, len(val_loader)),
                "val_roc_auc": roc_auc,
                "val_pr_auc": pr_auc,
                "val_sensitivity": sens,
                "val_specificity": spec,
            })

            print(
                f"Fold {fold} | Epoch [{epoch+1}/{TOTAL_EPOCHS}] | Loss: {train_loss/max(1, len(train_loader)):.4f} "
                f"| Val AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f}"
            )

        print(f"Fold {fold} Best Val ROC-AUC: {best_val_auc:.4f} (saved to {best_model_path})")
        wandb.finish()


if __name__ == "__main__":
    run_tier2_cross_validation()