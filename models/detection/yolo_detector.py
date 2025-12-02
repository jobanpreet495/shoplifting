import torch
import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict


class YOLODetector:
    """
    YOLOv10 object detection wrapper
    Detects: person, product, bag, hand, shelf
    """
    
    def __init__(self, model_path: str, conf_threshold: float = 0.5, device: str = 'cuda'):
        self.device = device
        self.conf_threshold = conf_threshold
        
        # Load YOLOv10 model
        self.model = YOLO(model_path)
        self.model.to(device)
        
        # Class mapping (customize based on your trained model)
        self.class_names = {
            0: 'person',
            1: 'product',
            2: 'bag',
            3: 'hand',
            4: 'shelf',
            5: 'cart',
            6: 'basket'
        }
        
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Run detection on a single frame
        
        Returns:
            List of detections with format:
            {
                'class': str,
                'bbox': [x1, y1, x2, y2],
                'confidence': float,
                'features': np.ndarray  # For tracking
            }
        """
        # Run inference
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        
        detections = []
        
        for box in results.boxes:
            # Extract detection info
            bbox = box.xyxy[0].cpu().numpy().astype(int)  # [x1, y1, x2, y2]
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            if cls_id not in self.class_names:
                continue
            
            # Extract features for tracking (using last layer before detection head)
            # This is a simplified version - in production, extract from backbone
            x1, y1, x2, y2 = bbox
            crop = frame[y1:y2, x1:x2]
            features = self._extract_features(crop)
            
            detections.append({
                'class': self.class_names[cls_id],
                'bbox': bbox.tolist(),
                'confidence': conf,
                'features': features
            })
        
        return detections
    
    def _extract_features(self, crop: np.ndarray) -> np.ndarray:
        """
        Extract appearance features for tracking
        In production, use a dedicated ReID model or YOLO backbone features
        """
        # Simple histogram-based features for demo
        # In production: use ResNet50 or OSNet features
        crop_resized = cv2.resize(crop, (64, 128))
        
        # Color histogram
        hsv = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        features = cv2.normalize(hist, hist).flatten()
        
        return features
    
    @torch.no_grad()
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """Batch detection for multiple frames"""
        results = self.model(frames, conf=self.conf_threshold, verbose=False)
        
        batch_detections = []
        for result in results:
            frame_detections = []
            for box in result.boxes:
                bbox = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                if cls_id in self.class_names:
                    frame_detections.append({
                        'class': self.class_names[cls_id],
                        'bbox': bbox.tolist(),
                        'confidence': conf
                    })
            
            batch_detections.append(frame_detections)
        
        return batch_detections