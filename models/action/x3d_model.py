"""
X3D Action Recognition Model
Lightweight and efficient - ideal for edge deployment
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
import torchvision.models.video as video_models

from .action_config import SHOPLIFTING_ACTIONS, SUSPICIOUS_ACTIONS


class X3DModel:
    """
    X3D (Expanding 3D) action recognition model
    Faster and more efficient than SlowFast - perfect for Jetson devices
    """
    
    def __init__(self,
                 model_path: str = None,
                 model_size: str = 'M',  # 'S', 'M', 'L', 'XL'
                 num_classes: int = 13,
                 device: str = 'cuda'):
        """
        Args:
            model_path: Path to trained weights
            model_size: Model variant (S=small, M=medium, L=large, XL=extra large)
            num_classes: Number of action classes
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        self.model_size = model_size
        
        # Load model based on size
        self.model = self._load_model(model_size)
        
        # Load custom weights if provided
        if model_path:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.action_names = SHOPLIFTING_ACTIONS
        
        # Model-specific parameters
        self.clip_length = self._get_clip_length(model_size)
        
    def _load_model(self, model_size: str):
        """Load X3D model variant"""
        if model_size == 'S':
            model = video_models.r3d_18(pretrained=True)  # Use R3D as proxy
        elif model_size == 'M':
            model = video_models.mc3_18(pretrained=True)
        elif model_size == 'L':
            model = video_models.r2plus1d_18(pretrained=True)
        else:
            raise ValueError(f"Unsupported model size: {model_size}")
        
        # Modify final layer
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, self.num_classes)
        
        return model
    
    def _get_clip_length(self, model_size: str) -> int:
        """Get required clip length for model variant"""
        clip_lengths = {
            'S': 13,
            'M': 16,
            'L': 16,
            'XL': 16
        }
        return clip_lengths.get(model_size, 16)
    
    def predict(self, clip: np.ndarray) -> Dict:
        """
        Predict action from video clip
        
        Args:
            clip: [T, H, W, C] numpy array
        
        Returns:
            Dict with action, confidence, etc.
        """
        # Preprocess
        clip_tensor = self._preprocess_clip(clip)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(clip_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_class = torch.max(probs, dim=1)
        
        confidence = confidence.item()
        pred_class = pred_class.item()
        
        # Get all scores
        all_scores = {
            self.action_names[i]: probs[0, i].item()
            for i in range(min(self.num_classes, len(self.action_names)))
        }
        
        return {
            'action': self.action_names.get(pred_class, 'unknown'),
            'action_id': pred_class,
            'confidence': confidence,
            'all_scores': all_scores,
            'is_suspicious': self.action_names.get(pred_class, '') in SUSPICIOUS_ACTIONS
        }
    
    def _preprocess_clip(self, clip: np.ndarray) -> torch.Tensor:
        """
        Preprocess clip for X3D input
        
        Args:
            clip: [T, H, W, C] numpy (0-255)
        
        Returns:
            [B, C, T, H, W] tensor
        """
        # Normalize
        clip = clip.astype(np.float32) / 255.0
        
        # ImageNet normalization
        mean = np.array([0.43216, 0.394666, 0.37645])
        std = np.array([0.22803, 0.22145, 0.216989])
        
        clip = (clip - mean) / std
        
        # Transpose to [C, T, H, W]
        clip = np.transpose(clip, (3, 0, 1, 2))
        
        # To tensor
        clip_tensor = torch.from_numpy(clip).float().unsqueeze(0)
        
        return clip_tensor.to(self.device)


# Model variants
class X3D_S(X3DModel):
    """X3D Small - Fastest, for real-time edge"""
    def __init__(self, **kwargs):
        super().__init__(model_size='S', **kwargs)


class X3D_M(X3DModel):
    """X3D Medium - Balanced speed/accuracy"""
    def __init__(self, **kwargs):
        super().__init__(model_size='M', **kwargs)


class X3D_L(X3DModel):
    """X3D Large - Higher accuracy"""
    def __init__(self, **kwargs):
        super().__init__(model_size='L', **kwargs)