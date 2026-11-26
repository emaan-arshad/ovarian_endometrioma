import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

from data_loaders.mri_dataset import EndoMRIDataset
from models.models import get_medicalnet_resnet50

MASTER_CSV = r"D:\FYP_Endometrioma_Project\data\master_metadata.csv"
WEIGHTS_PATH = r"D:\FYP_Endometrioma_Project\models\resnet_50_23dataset.pth"
CHECKPOINT_DIR = r"D:\FYP_Endometrioma_Project\outputs\checkpoints"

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

def run_cross_validation(target_fold=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Tier 1 on Device: {device}")
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    folds_to_run = [target_fold] if target_fold is not None else range(5)
    
    for fold in folds_to_run:
        print(f"\n=================== STARTING FOLD {fold} ===================")
        
        # Initialize W&B tracking run
        wandb.init(
            project="FYP_Endometrioma_Detection",
            name=f"Tier1_Uncropped_Fold_{fold}",
            config={"tier": 1, "fold": fold, "lr": 1e-4, "epochs": 30, "batch_size": 2},
            reinit=True
        )
        
        train_dataset = EndoMRIDataset(MASTER_CSV, fold_idx=fold, is_train=True)
        val_dataset = EndoMRIDataset(MASTER_CSV, fold_idx=fold, is_train=False)
        
        train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=1)
        
        model = get_medicalnet_resnet50(WEIGHTS_PATH).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
        
        for epoch in range(30):
            model.train()
            train_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device).unsqueeze(1)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
            # Validation Step
            model.eval()
            val_loss = 0.0
            all_labels = []
            all_probs = []
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device).unsqueeze(1)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    probs = torch.sigmoid(outputs).cpu().numpy()
                    all_probs.extend(probs)
                    all_labels.extend(labels.cpu().numpy())
            
            all_labels = np.array(all_labels).flatten()
            all_probs = np.array(all_probs).flatten()
            
            roc_auc, pr_auc, sens, spec = calculate_metrics(all_labels, all_probs)
            
            # Log metrics directly to W&B
            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss / len(train_loader),
                "val_loss": val_loss / len(val_loader),
                "val_roc_auc": roc_auc,
                "val_pr_auc": pr_auc,
                "val_sensitivity": sens,
                "val_specificity": spec
            })
            
            print(f"Epoch [{epoch+1}/30] | Loss: {train_loss/len(train_loader):.4f} | Val AUC: {roc_auc:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f}")
            
            # --- PER-EPOCH CHECKPOINT SAVING ---
            checkpoint_filename = f"tier1_fold_{fold}_epoch_{epoch+1}.pth"
            checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_filename)
            torch.save({
                'epoch': epoch + 1,
                'fold': fold,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_roc_auc': roc_auc
            }, checkpoint_path)
            
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Tier 1 Training")
    parser.add_argument("--fold", type=int, default=None, help="Specify a single cross-validation fold (0-4) to run")
    args = parser.parse_args()
    
    run_cross_validation(target_fold=args.fold)