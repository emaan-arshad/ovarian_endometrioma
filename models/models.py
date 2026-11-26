import torch
import torch.nn as nn
from monai.networks.nets import resnet50

def get_medicalnet_resnet50(pretrained_weights_path=None):
    """
    Initializes 3D ResNet-50 backbone with shortcut-type B matching MedicalNet's configuration.
    """
    # Initialize 3D ResNet-50 for 1 input channel and 1 output class (binary classification)
    model = resnet50(spatial_dims=3, n_input_channels=1, num_classes=1, feed_forward=True, shortcut_type='B')
    
    if pretrained_weights_path:
        checkpoint = torch.load(pretrained_weights_path, map_location="cpu")
        
        # MedicalNet checkpoints wrap parameters inside a 'state_dict' key
        state_dict = checkpoint.get('state_dict', checkpoint)
        model_dict = model.state_dict()
        
        # Strip out mismatched layers (e.g., classification FC heads) and shapes
        filtered_dict = {}
        for k, v in state_dict.items():
            # Clean module prefix if saved under DataParallel
            clean_key = k.replace("module.", "")
            if clean_key in model_dict and v.shape == model_dict[clean_key].shape:
                filtered_dict[clean_key] = v
                
        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        print(f"Successfully loaded {len(filtered_dict)} layers from MedicalNet weights.")
    else:
        print("Warning: Initializing 3D ResNet-50 without pre-trained weights.")

    return model