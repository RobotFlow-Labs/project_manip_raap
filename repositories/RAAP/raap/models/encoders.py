import torch
import torch.nn as nn
import sys
from pathlib import Path
from .components import SimpleArgs

# Add parent directory to path to import SiglipVisionTower
# sys.path.append(str(Path(__file__).parent.parent.parent))
# from models.multimodal_encoder.siglip_encoder import SiglipVisionTower
from .siglip_encoder import SiglipVisionTower

class ImageEncoder(nn.Module):
    """Image encoder using SiglipVisionTower"""
    def __init__(self, img_feature_dim=512, vision_tower_name="google/siglip-so400m-patch14-384", freeze_vision_tower=True):
        super().__init__()
        # Create simple args for SiglipVisionTower
        args = SimpleArgs()
        
        # Initialize SiglipVisionTower
        self.vision_tower = SiglipVisionTower(vision_tower_name, args, delay_load=False)
        
        # Freeze vision tower parameters if requested
        if freeze_vision_tower:
            for param in self.vision_tower.parameters():
                param.requires_grad = False
            print(f"Frozen {sum(p.numel() for p in self.vision_tower.parameters())} parameters in vision tower")
        
        # Get the actual hidden size from the vision tower
        vision_hidden_size = self.vision_tower.hidden_size
        
        # Project to desired feature dimension if different
        if vision_hidden_size != img_feature_dim:
            self.proj = nn.Linear(vision_hidden_size, img_feature_dim)
        else:
            self.proj = nn.Identity()
        
        self.img_feature_dim = img_feature_dim
        self.freeze_vision_tower = freeze_vision_tower
        
    def forward(self, x):
        # x: (batch_size, 3, H, W)
        # SiglipVisionTower expects the input in the correct format
        if self.freeze_vision_tower:
            with torch.no_grad():
                features = self.vision_tower(x)  # (batch_size, 1, hidden_size) for cls_patch
        else:
            features = self.vision_tower(x)  # (batch_size, 1, hidden_size) for cls_patch
        
        # If using cls_patch, we get (batch_size, 1, hidden_size)
        if features.dim() == 3 and features.shape[1] == 1:
            features = features.squeeze(1)  # (batch_size, hidden_size)
        elif features.dim() == 3:
            # If using patch features, take the mean
            features = features.mean(dim=1)  # (batch_size, hidden_size)
        
        # Project to desired dimension
        features = self.proj(features)  # (batch_size, img_feature_dim)
        return features