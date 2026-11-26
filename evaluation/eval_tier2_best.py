import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, roc_curve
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
MODELS_DIR = r"D:\FYP_Endometrioma_Project\models"
CHECKPOINT_DIR = r"D:\FYP_Endometrioma_Project\outputs\checkpoints"
RESULTS_DIR = r"D:\FYP_Endometrioma_Project\outputs\results"


def compute_metrics(y_true, y_probs, threshold=0.5):
    roc_auc = roc_auc_score(y_true, y_probs)
    pr_auc = average_precision_score(y_true, y_probs)

    preds = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens_05 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec_05 = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Optimal Youden's J threshold
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    best_idx = int(np.argmax(tpr - fpr))
    opt_thresh = float(thresholds[best_idx])
    opt_preds = (y_probs >= opt_thresh).astype(int)
    tn_o, fp_o, fn_o, tp_o = confusion_matrix(y_true, opt_preds, labels=[0, 1]).ravel()
    sens_opt = tp_o / (tp_o + fn_o) if (tp_o + fn_o) > 0 else 0.0
    spec_opt = tn_o / (tn_o + fp_o) if (tn_o + fp_o) > 0 else 0.0

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sensitivity_05": sens_05,
        "specificity_05": spec_05,
        "opt_threshold": opt_thresh,
        "sensitivity_opt": sens_opt,
        "specificity_opt": spec_opt,
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating Tier 2 best.pth checkpoints on {device}...\n")

    fold_records = []
    oof_true, oof_probs = [], []

    for fold in range(5):
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"tier2_fold_{fold}_best.pth")
        seg_path = os.path.join(MODELS_DIR, f"uterus_segmentor_fold_{fold}.pth")

        if not os.path.exists(ckpt_path):
            print(f"[Skip] Missing {ckpt_path}")
            continue

        val_transforms = Compose([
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

        val_dataset = EndoMRIDataset(MASTER_CSV, fold_idx=fold, is_train=False, transforms=val_transforms)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

        model = get_medicalnet_resnet50(pretrained_weights_path=None).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()

        y_true, y_probs = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                logits = model(images)
                probs = torch.sigmoid(logits).view(-1).cpu().numpy()
                y_probs.extend(probs.tolist())
                y_true.extend(labels.view(-1).cpu().numpy().tolist())

        y_true = np.array(y_true)
        y_probs = np.array(y_probs)
        oof_true.extend(y_true.tolist())
        oof_probs.extend(y_probs.tolist())

        m = compute_metrics(y_true, y_probs, threshold=0.5)
        m["fold"] = fold
        fold_records.append(m)

        print(
            f"Fold {fold} | ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
            f"Sens@0.5: {m['sensitivity_05']:.4f} | Spec@0.5: {m['specificity_05']:.4f} | "
            f"Youden Sens/Spec: {m['sensitivity_opt']:.4f}/{m['specificity_opt']:.4f}"
        )

    res_df = pd.DataFrame(fold_records)
    out_csv = os.path.join(RESULTS_DIR, "tier2_best_5fold_metrics.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n=== TIER 2 EARLY-STOPPED (best.pth) 5-FOLD SUMMARY (MEAN ± STD) ===")
    for col in ["roc_auc", "pr_auc", "sensitivity_05", "specificity_05", "sensitivity_opt", "specificity_opt"]:
        print(f"{col:18s}: {res_df[col].mean():.4f} ± {res_df[col].std():.4f}")

    oof_m = compute_metrics(np.array(oof_true), np.array(oof_probs), threshold=0.5)
    print(
        f"\nPooled Out-of-Fold (N={len(oof_true)}) | ROC-AUC: {oof_m['roc_auc']:.4f} | "
        f"PR-AUC: {oof_m['pr_auc']:.4f} | Sens@0.5: {oof_m['sensitivity_05']:.4f} | Spec@0.5: {oof_m['specificity_05']:.4f}"
    )
    print(f"\nSaved metrics table to: {out_csv}")


if __name__ == "__main__":
    main()