import torch
import torch.nn as nn
import torch.nn.functional as F
from models.models import get_medicalnet_resnet50


class MRI3DEncoderWithFeatures(nn.Module):
    """
    Wraps MedicalNet 3D ResNet-50 to expose:
      - `logits`: [B, 1] binary classification output
      - `feat_vec`: [B, 2048] global pooled MRI embedding (for Tier 4 DMKD & Drop-Replace)
      - `proj_vec`: [B, 128] L2-normalized projection vector (for Tier 3 InfoNCE contrastive loss)
    """

    def __init__(self, proj_dim=128, pretrained_weights_path=None, tier2_ckpt_path=None, device="cpu"):
        super().__init__()
        self.backbone = get_medicalnet_resnet50(pretrained_weights_path=pretrained_weights_path)

        if tier2_ckpt_path is not None:
            ckpt = torch.load(tier2_ckpt_path, map_location=device)
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.backbone.load_state_dict(state_dict)

        self.projector = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, proj_dim),
        )

    def extract_pooled_features(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        act_layer = getattr(self.backbone, "act", getattr(self.backbone, "relu", None))
        if act_layer is not None:
            x = act_layer(x)
        if not getattr(self.backbone, "no_max_pool", False):
            x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)  # [B, 2048]

    def forward(self, x, return_features=False):
        feat_vec = self.extract_pooled_features(x)
        logits = self.backbone.fc(feat_vec)

        if not return_features:
            return logits

        proj_vec = F.normalize(self.projector(feat_vec), dim=-1)
        return {
            "logits": logits,
            "feat_vec": feat_vec,
            "proj_vec": proj_vec,
        }