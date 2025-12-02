"""
SlowFast Action Recognition Model
Two-pathway model: Slow pathway (spatial) + Fast pathway (temporal)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
import torchvision.models.video as video_models

from .action_config import SHOPLIFTING_ACTIONS, SUSPICIOUS_ACTIONS


class SlowFastModel:
    """
    SlowFast action recognition model wrapper
    Analyzes video clips to detect actions/behaviors
    """
    
    def __init__(self, 
                 model_path: str = None,
                 num_classes: int = 13,
                 device: str = 'cuda',
                 pretrained: bool = True):
        """
        Args:
            model_path: Path to trained model weights
            num_classes: Number of action classes
            device: 'cuda' or 'cpu'
            pretrained: Use pretrained weights
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        
        # Load model
        if pretrained and model_path is None:
            # Use PyTorch's pretrained SlowFast (Kinetics-400)
            # In production, you'll fine-tune on retail dataset
            self.model = video_models.slowfast_r50(pretrained=True)
            
            # Modify final layer for our classes
            self.model.blocks[6].proj = nn.Linear(
                self.model.blocks[6].proj.in_features,
                num_classes
            )
        else:
            # Load custom trained model
            self.model = self._build_slowfast_model()
            if model_path:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Action classes
        self.action_names = SHOPLIFTING_ACTIONS
        
    def _build_slowfast_model(self):
        """Build SlowFast architecture from scratch"""
        # Use torchvision's implementation
        model = video_models.slowfast_r50(pretrained=False)
        
        # Modify for our number of classes
        model.blocks[6].proj = nn.Linear(
            model.blocks[6].proj.in_features,
            self.num_classes
        )
        
        return model
    
    def predict(self, clip: np.ndarray) -> Dict:
        """
        Predict action from a video clip
        
        Args:
            clip: Video clip [T, H, W, C] numpy array
                  T = temporal (e.g., 32 frames)
                  H, W = spatial dimensions (224x224)
                  C = channels (3)
        
        Returns:
            {
                'action': str,
                'action_id': int,
                'confidence': float,
                'all_scores': dict
            }
        """
        # Preprocess clip
        clip_tensor = self._preprocess_clip(clip)
        
        # Inference
        with torch.no_grad():
            # SlowFast expects two pathways
            slow_pathway = clip_tensor  # Full temporal resolution
            fast_pathway = self._create_fast_pathway(clip_tensor)  # Higher temporal resolution
            
            # Forward pass
            outputs = self.model([slow_pathway, fast_pathway])
            
            # Get probabilities
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_class = torch.max(probs, dim=1)
            
            confidence = confidence.item()
            pred_class = pred_class.item()
        
        # Get all class scores
        all_scores = {
            self.action_names[i]: probs[0, i].item() 
            for i in range(self.num_classes)
        }
        
        return {
            'action': self.action_names[pred_class],
            'action_id': pred_class,
            'confidence': confidence,
            'all_scores': all_scores,
            'is_suspicious': self.action_names[pred_class] in SUSPICIOUS_ACTIONS
        }
    
    def predict_batch(self, clips: List[np.ndarray]) -> List[Dict]:
        """Predict actions for multiple clips (batch processing)"""
        results = []
        
        # Batch processing
        clip_tensors = [self._preprocess_clip(clip) for clip in clips]
        
        # Stack into batch
        batch_slow = torch.stack(clip_tensors, dim=0)
        batch_fast = torch.stack([self._create_fast_pathway(ct) for ct in clip_tensors], dim=0)
        
        with torch.no_grad():
            outputs = self.model([batch_slow, batch_fast])
            probs = torch.softmax(outputs, dim=1)
        
        # Process each result
        for i in range(len(clips)):
            confidence, pred_class = torch.max(probs[i], dim=0)
            
            results.append({
                'action': self.action_names[pred_class.item()],
                'action_id': pred_class.item(),
                'confidence': confidence.item(),
                'is_suspicious': self.action_names[pred_class.item()] in SUSPICIOUS_ACTIONS
            })
        
        return results
    
    def _preprocess_clip(self, clip: np.ndarray) -> torch.Tensor:
        """
        Preprocess clip for model input
        
        Args:
            clip: [T, H, W, C] numpy array (0-255)
        
        Returns:
            [C, T, H, W] tensor (normalized)
        """
        # Convert to float and normalize to [0, 1]
        clip = clip.astype(np.float32) / 255.0
        
        # Normalize using ImageNet stats (standard for video models)
        mean = np.array([0.45, 0.45, 0.45])
        std = np.array([0.225, 0.225, 0.225])
        
        clip = (clip - mean) / std
        
        # Convert from [T, H, W, C] to [C, T, H, W]
        clip = np.transpose(clip, (3, 0, 1, 2))
        
        # Convert to tensor
        clip_tensor = torch.from_numpy(clip).float()
        
        # Add batch dimension [1, C, T, H, W]
        clip_tensor = clip_tensor.unsqueeze(0)
        
        return clip_tensor.to(self.device)
    
    def _create_fast_pathway(self, slow_pathway: torch.Tensor) -> torch.Tensor:
        """
        Create fast pathway from slow pathway
        Fast pathway: higher temporal resolution, lower channel capacity
        
        Args:
            slow_pathway: [B, C, T, H, W]
        
        Returns:
            fast_pathway: [B, C, alpha*T, H, W] where alpha=4
        """
        # Alpha ratio (fast pathway has 4x more frames)
        alpha = 4
        
        # Interpolate temporal dimension
        B, C, T, H, W = slow_pathway.shape
        
        # Upsample temporal dimension
        fast_pathway = torch.nn.functional.interpolate(
            slow_pathway.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W),
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )
        
        # For simplicity, we'll just repeat frames
        # In full implementation, use actual temporal upsampling
        fast_pathway = slow_pathway.repeat(1, 1, alpha, 1, 1)
        
        return fast_pathway


class SlowFastR50(SlowFastModel):
    """SlowFast with ResNet-50 backbone"""
    pass


class SlowFastR101(SlowFastModel):
    """SlowFast with ResNet-101 backbone (more accurate, slower)"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = video_models.slowfast_r101(pretrained=True)
        self.model.blocks[6].proj = nn.Linear(
            self.model.blocks[6].proj.in_features,
            self.num_classes
        )
        self.model = self.model.to(self.device)