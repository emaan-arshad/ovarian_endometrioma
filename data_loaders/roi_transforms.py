import torch
import numpy as np
from monai.transforms import MapTransform, DivisiblePad
from monai.networks.nets import UNet


class DynamicAsymmetricUterusCropd(MapTransform):
    def __init__(self, keys, segmentor_weights_path, device="cuda"):
        super().__init__(keys)
        self.device = device
        self.pad_to_16 = DivisiblePad(k=16)

        self.segmentor = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            norm="instance",
        ).to(self.device)
        self.segmentor.load_state_dict(
            torch.load(segmentor_weights_path, map_location=self.device, weights_only=True)
        )
        self.segmentor.eval()

        # Asymmetric anatomical margins in mm (1.0 x 1.0 x 1.0 mm spacing in RAS orientation):
        # X: Left=20, Right=20 | Y: Posterior=40 (Pouch of Douglas), Anterior=1 | Z: Inferior=15, Superior=50
        self.pad_left = 20
        self.pad_right = 20
        self.pad_posterior = 40
        self.pad_anterior = 1
        self.pad_inferior = 15
        self.pad_superior = 50

    def __call__(self, data):
        d = dict(data)
        orig_shape = d["image"].shape[1:]  # (X, Y, Z) in RAS orientation

        # Pad to multiple of 16 for the 4-stage 3D U-Net
        padded_img = self.pad_to_16(d["image"])

        with torch.no_grad():
            img_tensor = padded_img.unsqueeze(0).to(self.device)
            pred_logits = self.segmentor(img_tensor)
            pred_mask = (torch.sigmoid(pred_logits) > 0.5).cpu().squeeze().numpy()

        # Trim mask back to original unpadded spatial dimensions
        pred_mask = pred_mask[: orig_shape[0], : orig_shape[1], : orig_shape[2]]

        nonzero_coords = np.argwhere(pred_mask > 0)
        if len(nonzero_coords) == 0:
            return d  # Fallback to full volume if no uterus mask is predicted

        # Unpack in (X, Y, Z) order matching RAS orientation
        x_min, y_min, z_min = nonzero_coords.min(axis=0)
        x_max, y_max, z_max = nonzero_coords.max(axis=0)

        # Apply asymmetric padding clamped to volume boundaries
        x_min = max(0, x_min - self.pad_left)
        x_max = min(orig_shape[0], x_max + self.pad_right + 1)
        y_min = max(0, y_min - self.pad_posterior)
        y_max = min(orig_shape[1], y_max + self.pad_anterior + 1)
        z_min = max(0, z_min - self.pad_inferior)
        z_max = min(orig_shape[2], z_max + self.pad_superior + 1)

        for key in self.keys:
            d[key] = d[key][:, x_min:x_max, y_min:y_max, z_min:z_max]

        return d