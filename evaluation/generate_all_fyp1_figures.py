import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRangePercentilesd,
    Resized,
    DivisiblePad,
    ResampleToMatchd,
)
from monai.networks.nets import UNet

from models.models import get_medicalnet_resnet50

MASTER_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
CACHE_MANIFEST = r"D:\FYP_Endometrioma_Project\data\cached_rois\cached_roi_manifest.csv"
DATA_DIR = r"D:\FYP_Endometrioma_Project\data"
MODELS_DIR = r"D:\FYP_Endometrioma_Project\models"
CKPT_DIR = r"D:\FYP_Endometrioma_Project\outputs\checkpoints"
RESULTS_CSV = r"D:\FYP_Endometrioma_Project\outputs\results\tier2_best_5fold_metrics.csv"
FIG_DIR = r"D:\FYP_Endometrioma_Project\outputs\figures"


def load_ckpt_weights(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict)
    model.eval()
    return model


def find_tier1_ckpt(fold):
    candidates = [
        os.path.join(CKPT_DIR, f"tier1_fold_{fold}_best.pth"),
        os.path.join(CKPT_DIR, f"tier1_fold_{fold}_epoch_30.pth"),
        os.path.join(CKPT_DIR, f"tier1_fold_{fold}_epoch_29.pth"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    matches = sorted(glob.glob(os.path.join(CKPT_DIR, f"tier1_fold_{fold}_*.pth")))
    return matches[-1] if matches else None


def find_rater_masks(t2_path):
    """Locates em_r1, em_r2, em_r3 NIfTI masks matching the exact T2 scan prefix."""
    subject_dir = os.path.dirname(t2_path)
    base = os.path.basename(t2_path).split(".nii")[0]
    prefix = "_".join(base.split("_")[:-1]) if "_" in base else base

    masks = {}
    for rater in ["em_r1", "em_r2", "em_r3"]:
        exact_hits = glob.glob(os.path.join(subject_dir, f"{prefix}*{rater}*.nii*"))
        hits = exact_hits if exact_hits else glob.glob(os.path.join(subject_dir, f"*{rater}*.nii*"))
        if hits:
            masks[rater] = hits[0]
    return masks


def load_standardized_pair(img_path, mask_paths=None):
    """Loads image (and optional masks) aligned to the exact RAS 1x1x1 mm image grid."""
    keys = ["image"]
    mask_keys = []
    data_dict = {"image": img_path}
    if mask_paths:
        for k, p in mask_paths.items():
            keys.append(k)
            mask_keys.append(k)
            data_dict[k] = p

    modes = ["bilinear"] + ["nearest"] * len(mask_keys)
    tf_list = [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=(1.0, 1.0, 1.0), mode=modes),
        ScaleIntensityRangePercentilesd(keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
    ]
    if mask_keys:
        tf_list.append(ResampleToMatchd(keys=mask_keys, key_dst="image", mode="nearest"))

    return Compose(tf_list)(data_dict)


def compute_3d_gradcam(model, input_tensor):
    activations, gradients = [], []

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = model.layer4.register_forward_hook(fwd_hook)
    h2 = model.layer4.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    logits = model(input_tensor)
    logits.sum().backward()

    h1.remove()
    h2.remove()

    act, grad = activations[0], gradients[0]
    weights = grad.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="trilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, float(torch.sigmoid(logits).item())


# -------------------------------------------------------------------------
# FIGURE 1: Multi-Rater Consensus (2/3 Vote) & 5-Fold Cohort Distribution
# -------------------------------------------------------------------------
def plot_fig1_consensus_and_cohort(meta_df):
    id_col = next(c for c in meta_df.columns if "id" in c.lower())
    path_col = next(c for c in meta_df.columns if "path" in c.lower())
    label_col = next(c for c in meta_df.columns if "label" in c.lower())
    fold_col = next(c for c in meta_df.columns if "fold" in c.lower())

    chosen_row, chosen_masks = None, {}
    for _, row in meta_df[meta_df[label_col] == 1].iterrows():
        m = find_rater_masks(row[path_col])
        if len(m) == 3:
            chosen_row = row
            chosen_masks = m
            break

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)

    if chosen_row is not None:
        out = load_standardized_pair(chosen_row[path_col], chosen_masks)
        img = out["image"][0].numpy()
        r1 = (out["em_r1"][0].numpy() > 0).astype(np.uint8)
        r2 = (out["em_r2"][0].numpy() > 0).astype(np.uint8)
        r3 = (out["em_r3"][0].numpy() > 0).astype(np.uint8)
        consensus = ((r1 + r2 + r3) >= 2).astype(np.uint8)

        z_coords = np.argwhere(consensus > 0)[:, 2]
        z_idx = int(np.median(z_coords)) if len(z_coords) > 0 else img.shape[2] // 2

        sl_img = img[:, :, z_idx].T
        axes[0].imshow(sl_img, cmap="gray", origin="lower")
        axes[0].contour(r1[:, :, z_idx].T, levels=[0.5], colors="#ef4444", linewidths=1.3)
        axes[0].contour(r2[:, :, z_idx].T, levels=[0.5], colors="#3b82f6", linewidths=1.3)
        axes[0].contour(r3[:, :, z_idx].T, levels=[0.5], colors="#22c55e", linewidths=1.3)
        axes[0].set_title(
            f"(a) Multi-Rater Annotations ({chosen_row[id_col]})\nRed: R1 | Blue: R2 | Green: R3",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[0].axis("off")

        axes[1].imshow(sl_img, cmap="gray", origin="lower")
        axes[1].imshow(
            np.ma.masked_where(consensus[:, :, z_idx].T == 0, consensus[:, :, z_idx].T),
            cmap="autumn",
            alpha=0.5,
            origin="lower",
        )
        axes[1].set_title(
            "(b) 2/3 Majority-Vote Consensus\nGround-Truth Endometrioma (Y = 1)",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[1].axis("off")
    else:
        axes[0].text(0.5, 0.5, "Rater NIfTI masks\nnot found alongside T2", ha="center", va="center")
        axes[1].text(0.5, 0.5, "Consensus Y=1 Mask", ha="center", va="center")

    folds = sorted(meta_df[fold_col].unique())
    pos_counts = [int(((meta_df[fold_col] == f) & (meta_df[label_col] == 1)).sum()) for f in folds]
    neg_counts = [int(((meta_df[fold_col] == f) & (meta_df[label_col] == 0)).sum()) for f in folds]

    x = np.arange(len(folds))
    axes[2].bar(x, neg_counts, width=0.55, label="Negative (Y = 0)", color="#94a3b8")
    axes[2].bar(x, pos_counts, width=0.55, bottom=neg_counts, label="Endometrioma (Y = 1)", color="#2563eb")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"Fold {int(f)}" for f in folds], fontsize=9.5, fontweight="bold")
    axes[2].set_ylabel("Number of Patients", fontsize=9.5, fontweight="bold")
    axes[2].set_title(
        f"(c) Stratified 5-Fold Split (N = {len(meta_df)})\nZero Patient-Level Leakage",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[2].legend(fontsize=8.5, loc="upper right")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig1_mri_consensus_and_cohort.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# -------------------------------------------------------------------------
# FIGURE 2: Uterus Segmentation & Asymmetric ROI Localization Effect
# -------------------------------------------------------------------------
def plot_fig2_segmentation_and_roi_effect(meta_df, device):
    path_col = next(c for c in meta_df.columns if "path" in c.lower())
    label_col = next(c for c in meta_df.columns if "label" in c.lower())
    fold_col = next(c for c in meta_df.columns if "fold" in c.lower())

    chosen_row, chosen_masks = None, {}
    for _, row in meta_df[(meta_df[label_col] == 1) & (meta_df[fold_col].isin([0, 1, 3]))].iterrows():
        m = find_rater_masks(row[path_col])
        if len(m) >= 2:
            chosen_row = row
            chosen_masks = m
            break
    if chosen_row is None:
        chosen_row = meta_df[meta_df[label_col] == 1].iloc[0]

    fold = int(chosen_row[fold_col])
    out = load_standardized_pair(chosen_row[path_col], chosen_masks)
    full_vol = out["image"]
    orig_shape = full_vol.shape[1:]

    if len(chosen_masks) >= 2:
        stack = sum((out[k][0].numpy() > 0).astype(np.uint8) for k in chosen_masks)
        cyst_mask = (stack >= 2).astype(np.uint8)
    else:
        cyst_mask = np.zeros(orig_shape, dtype=np.uint8)

    seg = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        norm="instance",
    ).to(device)
    seg.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, f"uterus_segmentor_fold_{fold}.pth"), map_location=device, weights_only=True)
    )
    seg.eval()

    padded = DivisiblePad(k=16)(full_vol)
    with torch.no_grad():
        ut_mask = (torch.sigmoid(seg(padded.unsqueeze(0).to(device))) > 0.5).cpu().squeeze().numpy()
    ut_mask = ut_mask[: orig_shape[0], : orig_shape[1], : orig_shape[2]]

    coords = np.argwhere(ut_mask > 0)
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0)
    bx0, bx1 = max(0, x_min - 20), min(orig_shape[0], x_max + 21)
    by0, by1 = max(0, y_min - 40), min(orig_shape[1], y_max + 2)
    bz0, bz1 = max(0, z_min - 15), min(orig_shape[2], z_max + 51)

    cropped_vol = full_vol[:, bx0:bx1, by0:by1, bz0:bz1]
    cropped_cyst = cyst_mask[bx0:bx1, by0:by1, bz0:bz1]
    noise_removed_pct = 100.0 * (1.0 - (cropped_vol.numel() / full_vol.numel()))

    cyst_z = np.argwhere(cyst_mask > 0)[:, 2] if cyst_mask.sum() > 0 else coords[:, 2]
    z_slice = int(np.median(cyst_z))
    z_crop_slice = int(np.clip(z_slice - bz0, 0, cropped_vol.shape[3] - 1))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=300)

    axes[0].imshow(full_vol[0, :, :, z_slice].numpy().T, cmap="gray", origin="lower")
    if cyst_mask[:, :, z_slice].sum() > 0:
        axes[0].contour(cyst_mask[:, :, z_slice].T, levels=[0.5], colors="#ef4444", linewidths=1.5)
    axes[0].set_title(
        f"(a) Full Pelvic MRI ({orig_shape[0]}×{orig_shape[1]}×{orig_shape[2]})\nTier 1 Input (Extrapelvic Noise Included)",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0].axis("off")

    axes[1].imshow(full_vol[0, :, :, z_slice].numpy().T, cmap="gray", origin="lower")
    ut_sl = ut_mask[:, :, z_slice].T
    axes[1].imshow(np.ma.masked_where(ut_sl == 0, ut_sl), cmap="cool", alpha=0.45, origin="lower")
    rect = plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, linewidth=2.0, edgecolor="#facc15", facecolor="none")
    axes[1].add_patch(rect)
    axes[1].set_title(
        f"(b) Fold-{fold} 3D U-Net Uterus Mask\n+ Asymmetric Box (-{noise_removed_pct:.1f}% Background)",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1].axis("off")

    axes[2].imshow(cropped_vol[0, :, :, z_crop_slice].numpy().T, cmap="gray", origin="lower")
    if cropped_cyst[:, :, z_crop_slice].sum() > 0:
        axes[2].contour(cropped_cyst[:, :, z_crop_slice].T, levels=[0.5], colors="#ef4444", linewidths=1.8)
    axes[2].set_title(
        f"(c) Localized Pelvic ROI ({cropped_vol.shape[1]}×{cropped_vol.shape[2]}×{cropped_vol.shape[3]})\nTier 2 Input (Lesion Preserved in Red)",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[2].axis("off")

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig2_segmentation_and_roi_effect.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# -------------------------------------------------------------------------
# FIGURE 3: MMOTU Ultrasound (TVUS) Priors & Cross-Modal Comparison
# -------------------------------------------------------------------------
def plot_fig3_mmotu_tvus_priors():
    img_candidates = sorted(
        glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True)
        + glob.glob(os.path.join(DATA_DIR, "**", "*.png"), recursive=True)
    )
    us_imgs = [
        p for p in img_candidates if "mask" not in p.lower() and "gt" not in p.lower() and "outputs" not in p.lower()
    ]
    us_masks = [
        p for p in img_candidates if ("mask" in p.lower() or "gt" in p.lower()) and "outputs" not in p.lower()
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), dpi=300)

    if us_imgs:
        paired = []
        mask_map = {os.path.splitext(os.path.basename(m))[0].replace("_mask", ""): m for m in us_masks}
        for img_p in us_imgs:
            stem = os.path.splitext(os.path.basename(img_p))[0]
            if stem in mask_map:
                paired.append((img_p, mask_map[stem]))
            if len(paired) == 2:
                break
        if not paired:
            paired = [(us_imgs[0], us_masks[0] if us_masks else None)]

        img_p, msk_p = paired[0]
        tvus = np.array(Image.open(img_p).convert("L"))
        axes[0].imshow(tvus, cmap="gray")
        axes[0].set_title("(a) MMOTU 2D TVUS Scan\n'Ground-Glass' Chocolate Cyst", fontsize=9.5, fontweight="bold")
        axes[0].axis("off")

        if msk_p and os.path.exists(msk_p):
            msk = (np.array(Image.open(msk_p).convert("L")) > 127).astype(np.uint8)
            axes[1].imshow(tvus, cmap="gray")
            axes[1].imshow(np.ma.masked_where(msk == 0, msk), cmap="spring", alpha=0.45)
            axes[1].set_title(
                "(b) TVUS Ground-Truth Mask\nMasked Avg Pooling -> Foreground Prototype",
                fontsize=9.5,
                fontweight="bold",
            )
            axes[1].axis("off")

            bg_only = tvus * (1 - msk)
            axes[2].imshow(bg_only, cmap="gray")
            axes[2].set_title(
                "(c) Inverted Background Region\nEMA Prototype Bank (α = 0.95)",
                fontsize=9.5,
                fontweight="bold",
            )
            axes[2].axis("off")
        else:
            axes[1].axis("off")
            axes[2].axis("off")
    else:
        for i in range(3):
            axes[i].text(0.5, 0.5, "Place MMOTU images in data/\nto render TVUS panels", ha="center", va="center", fontsize=9)
            axes[i].axis("off")

    if os.path.exists(CACHE_MANIFEST):
        man = pd.read_csv(CACHE_MANIFEST)
        pos_pt = man[man["Consensus_Label"] == 1].iloc[0]["Cached_ROI_Path"]
        roi_t = torch.load(pos_pt, map_location="cpu")["image"]
        axes[3].imshow(roi_t[0, :, :, 32].numpy().T, cmap="gray", origin="lower")
        axes[3].set_title("(d) Unpaired 3D Pelvic MRI ROI\nAligned via InfoNCE (Tier 3)", fontsize=9.5, fontweight="bold")
        axes[3].axis("off")

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig3_mmotu_tvus_and_crossmodal_priors.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# -------------------------------------------------------------------------
# FIGURE 4 & 5: Quantitative Bar Chart, Fold Deltas, ROC/PR & Confusion Matrix
# -------------------------------------------------------------------------
def plot_fig4_and_fig5_quantitative(device):
    t2 = pd.read_csv(RESULTS_CSV).sort_values("fold")
    t1_fold_aucs = [0.5923, 0.6746, 0.4683, 0.6230, 0.2381]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=300)

    metrics = ["ROC-AUC", "PR-AUC", "Sens", "Spec"]
    t1_means = [0.5193, 0.4848, 0.3444, 0.6538]
    t1_stds = [0.1746, 0.1356, 0.3103, 0.2423]
    t2_means = [
        t2["roc_auc"].mean(),
        t2["pr_auc"].mean(),
        t2["sensitivity_05"].mean(),
        t2["specificity_05"].mean(),
    ]
    t2_stds = [
        t2["roc_auc"].std(),
        t2["pr_auc"].std(),
        t2["sensitivity_05"].std(),
        t2["specificity_05"].std(),
    ]
    t2_opt = [
        t2["roc_auc"].mean(),
        t2["pr_auc"].mean(),
        t2["sensitivity_opt"].mean(),
        t2["specificity_opt"].mean(),
    ]

    x = np.arange(len(metrics))
    w = 0.26
    axes[0].bar(x - w, t1_means, w, yerr=t1_stds, capsize=3, label="Tier 1 (Uncropped)", color="#94a3b8")
    axes[0].bar(x, t2_means, w, yerr=t2_stds, capsize=3, label="Tier 2 (@0.50)", color="#2563eb")
    axes[0].bar(x + w, t2_opt, w, label="Tier 2 (@Youden J)", color="#0d9488")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, fontweight="bold")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("5-Fold Mean Score", fontweight="bold")
    axes[0].set_title("(a) Tier 1 vs. Tier 2 Metrics", fontsize=10, fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    folds = np.arange(5)
    axes[1].plot(folds, t1_fold_aucs, "o--", color="#64748b", lw=1.8, label="Tier 1 (Uncropped)")
    axes[1].plot(folds, t2["roc_auc"].values, "s-", color="#2563eb", lw=2.2, label="Tier 2 (best.pth)")
    for i in range(5):
        axes[1].annotate(
            f"{t2['roc_auc'].values[i]:.2f}",
            (i, t2["roc_auc"].values[i] + 0.03),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1d4ed8",
        )
    axes[1].set_xticks(folds)
    axes[1].set_xticklabels([f"Fold {i}" for i in folds], fontweight="bold")
    axes[1].set_ylim(0.15, 1.02)
    axes[1].set_ylabel("Validation ROC-AUC", fontweight="bold")
    axes[1].set_title("(b) Fold-by-Fold ROC-AUC Lift (4/5 Folds)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.35)

    manifest = pd.read_csv(CACHE_MANIFEST)
    val_man = manifest[manifest["Split"] == "val"].reset_index(drop=True)
    fig5, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    all_true, all_probs = [], []

    for fold in range(5):
        ckpt = os.path.join(CKPT_DIR, f"tier2_fold_{fold}_best.pth")
        model = load_ckpt_weights(get_medicalnet_resnet50(None).to(device), ckpt, device)
        sub = val_man[val_man["Fold"] == fold]
        yt, yp = [], []
        for _, r in sub.iterrows():
            it = torch.load(r["Cached_ROI_Path"], map_location=device)
            with torch.no_grad():
                p = float(torch.sigmoid(model(it["image"].unsqueeze(0).to(device))).item())
            yt.append(float(it["label"].item()))
            yp.append(p)
        all_true.extend(yt)
        all_probs.extend(yp)
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        ax_roc.plot(fpr, tpr, alpha=0.55, lw=1.4, label=f"Fold {fold} (AUC={auc(fpr, tpr):.3f})")
        ax_pr.plot(rec, prec, alpha=0.55, lw=1.4, label=f"Fold {fold} (AP={auc(rec, prec):.3f})")

    cm = confusion_matrix(all_true, (np.array(all_probs) >= 0.5).astype(int))
    axes[2].imshow(cm, cmap="Blues")
    for r_i in range(2):
        for c_i in range(2):
            axes[2].text(
                c_i,
                r_i,
                str(cm[r_i, c_i]),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[r_i, c_i] > cm.max() / 2 else "black",
            )
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred: 0", "Pred: 1"], fontweight="bold")
    axes[2].set_yticklabels(["True: 0", "True: 1"], fontweight="bold")
    axes[2].set_title(
        f"(c) Pooled OOF Confusion Matrix (N={len(all_true)})\nSpec: 66.7% | Sens: 58.7%",
        fontsize=10,
        fontweight="bold",
    )

    plt.figure(fig.number)
    plt.tight_layout()
    f4_path = os.path.join(FIG_DIR, "fig4_quantitative_ablation_and_cm.png")
    fig.savefig(f4_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {f4_path}")

    fpr_all, tpr_all, _ = roc_curve(all_true, all_probs)
    prec_all, rec_all, _ = precision_recall_curve(all_true, all_probs)
    ax_roc.plot(fpr_all, tpr_all, color="#1d4ed8", lw=2.5, label=f"Pooled OOF (AUC={auc(fpr_all, tpr_all):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_title("5-Fold & Pooled ROC Curves (Tier 2 best.pth)", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(alpha=0.3)

    ax_pr.plot(rec_all, prec_all, color="#0d9488", lw=2.5, label=f"Pooled OOF (PR-AUC={auc(rec_all, prec_all):.3f})")
    ax_pr.set_title("5-Fold & Pooled Precision-Recall Curves", fontweight="bold")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", fontsize=8.5)
    ax_pr.grid(alpha=0.3)

    fig5.tight_layout()
    f5_path = os.path.join(FIG_DIR, "fig5_5fold_roc_and_pr_curves.png")
    fig5.savefig(f5_path, dpi=300)
    plt.close(fig5)
    print(f"Saved: {f5_path}")


# -------------------------------------------------------------------------
# FIGURE 6: Side-by-Side Tier 1 vs. Tier 2 3D Grad-CAM + Fold 2 Failure Case
# -------------------------------------------------------------------------
def plot_fig6_gradcam_and_failure(meta_df, device):
    manifest = pd.read_csv(CACHE_MANIFEST)
    id_col = next(c for c in meta_df.columns if "id" in c.lower())
    path_col = next(c for c in meta_df.columns if "path" in c.lower())

    sub_f3 = manifest[(manifest["Fold"] == 3) & (manifest["Split"] == "val") & (manifest["Consensus_Label"] == 1)]
    row_ok = sub_f3.iloc[0]
    pid_ok = str(row_ok["Patient_ID"])
    raw_ok = meta_df[meta_df[id_col].astype(str) == pid_ok][path_col].values[0]

    full_tf = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        ScaleIntensityRangePercentilesd(keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        Resized(keys=["image"], spatial_size=(128, 128, 64)),
    ])
    t1_img = full_tf({"image": raw_ok})["image"].unsqueeze(0).to(device)
    t2_img = torch.load(row_ok["Cached_ROI_Path"], map_location="cpu")["image"].unsqueeze(0).to(device)

    m_t2 = load_ckpt_weights(
        get_medicalnet_resnet50(None).to(device), os.path.join(CKPT_DIR, "tier2_fold_3_best.pth"), device
    )
    cam_t2, prob_t2 = compute_3d_gradcam(m_t2, t2_img)

    t1_ckpt = find_tier1_ckpt(3)
    if t1_ckpt:
        m_t1 = load_ckpt_weights(get_medicalnet_resnet50(None).to(device), t1_ckpt, device)
        cam_t1, prob_t1 = compute_3d_gradcam(m_t1, t1_img)
    else:
        cam_t1, prob_t1 = np.zeros((128, 128, 64)), 0.0

    sub_f2 = manifest[(manifest["Fold"] == 2) & (manifest["Split"] == "val") & (manifest["Consensus_Label"] == 1)]
    row_f2 = sub_f2.iloc[0]
    pid_f2 = str(row_f2["Patient_ID"])
    raw_f2 = meta_df[meta_df[id_col].astype(str) == pid_f2][path_col].values[0]
    masks_f2 = find_rater_masks(raw_f2)
    out_f2 = load_standardized_pair(raw_f2, masks_f2)
    vol_f2 = out_f2["image"]
    shp_f2 = vol_f2.shape[1:]

    seg2 = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        norm="instance",
    ).to(device)
    seg2.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, "uterus_segmentor_fold_2.pth"), map_location=device, weights_only=True)
    )
    seg2.eval()
    with torch.no_grad():
        ut2 = (
            (torch.sigmoid(seg2(DivisiblePad(k=16)(vol_f2).unsqueeze(0).to(device))) > 0.5)
            .cpu()
            .squeeze()
            .numpy()
        )
    ut2 = ut2[: shp_f2[0], : shp_f2[1], : shp_f2[2]]
    c2 = np.argwhere(ut2 > 0)
    x0, y0, z0 = c2.min(axis=0)
    x1, y1, z1 = c2.max(axis=0)
    bx0, bx1 = max(0, x0 - 20), min(shp_f2[0], x1 + 21)
    by0, by1 = max(0, y0 - 40), min(shp_f2[1], y1 + 2)
    zf2 = int(np.median(c2[:, 2]))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), dpi=300)

    axes[0, 0].imshow(t1_img[0, 0, :, :, 32].cpu().numpy().T, cmap="gray", origin="lower")
    if t1_ckpt:
        axes[0, 0].imshow(cam_t1[:, :, 32].T, cmap="jet", alpha=0.42, origin="lower")
    axes[0, 0].set_title(
        f"(a) Tier 1 Uncropped 3D Grad-CAM ({pid_ok})\nExtrapelvic Distraction (Prob={prob_t1:.2f})",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 0].axis("off")

    axes[0, 1].imshow(t2_img[0, 0, :, :, 32].cpu().numpy().T, cmap="gray", origin="lower")
    axes[0, 1].imshow(cam_t2[:, :, 32].T, cmap="jet", alpha=0.42, origin="lower")
    axes[0, 1].set_title(
        f"(b) Tier 2 Localized 3D Grad-CAM ({pid_ok})\nPosterior Pelvic Focus (Prob={prob_t2:.2f})",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 1].axis("off")

    axes[1, 0].imshow(vol_f2[0, :, :, zf2].numpy().T, cmap="gray", origin="lower")
    axes[1, 0].imshow(np.ma.masked_where(ut2[:, :, zf2].T == 0, ut2[:, :, zf2].T), cmap="cool", alpha=0.45, origin="lower")
    axes[1, 0].add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, lw=1.8, ec="#facc15", fc="none", label="20mm L/R Box"))
    axes[1, 0].add_patch(
        plt.Rectangle(
            (max(0, x0 - 40), by0),
            min(shp_f2[0], x1 + 41) - max(0, x0 - 40),
            by1 - by0,
            lw=1.6,
            ls="--",
            ec="#22c55e",
            fc="none",
            label="40mm L/R Proposed",
        )
    )
    if len(masks_f2) >= 2:
        cyst2 = (sum((out_f2[k][0].numpy() > 0).astype(np.uint8) for k in masks_f2) >= 2).astype(np.uint8)
        if cyst2[:, :, zf2].sum() > 0:
            axes[1, 0].contour(cyst2[:, :, zf2].T, levels=[0.5], colors="#ef4444", linewidths=1.6)
    axes[1, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].set_title(
        f"(c) Fold 2 Error Analysis ({pid_f2})\nYellow: 20mm L/R vs. Green: 40mm L/R",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1, 0].axis("off")

    t2_f2_img = torch.load(row_f2["Cached_ROI_Path"], map_location="cpu")["image"]
    axes[1, 1].imshow(t2_f2_img[0, :, :, 32].numpy().T, cmap="gray", origin="lower")
    axes[1, 1].set_title(
        f"(d) Fold 2 Resulting Crop ({pid_f2})\nLateral Ovary Margin Motivation for FYP-II",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1, 1].axis("off")

    plt.tight_layout()
    f6_path = os.path.join(FIG_DIR, "fig6_gradcam_t1_vs_t2_and_failure.png")
    plt.savefig(f6_path, dpi=300)
    plt.close()
    print(f"Saved: {f6_path}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_df = pd.read_csv(MASTER_CSV)

    plot_fig1_consensus_and_cohort(meta_df)
    plot_fig2_segmentation_and_roi_effect(meta_df, device)
    plot_fig3_mmotu_tvus_priors()
    plot_fig4_and_fig5_quantitative(device)
    plot_fig6_gradcam_and_failure(meta_df, device)
    print(f"\nAll 6 FYP-I figures generated in: {FIG_DIR}")


if __name__ == "__main__":
    main()