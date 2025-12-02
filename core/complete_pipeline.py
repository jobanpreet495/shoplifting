"""
Complete Shoplifting Detection Pipeline
Integrates all components: Detection → Tracking → Action → Behavior → Alerts
"""

import cv2
import numpy as np
from collections import deque
import time
from typing import Dict, List

from models.detection.yolo_detector import YOLODetector
from models.detection.tracker import ObjectTracker
from models.action.action_buffer import ActionBuffer
from models.action.x3d_model import X3D_M
from core.behavior_engine import BehaviorEngine
from core.alert_manager import AlertManager


class ShopliftingDetectionSystem:
    """
    Complete end-to-end shoplifting detection system
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: System configuration dict
        """
        self.config = config
        
        print("🔧 Initializing Shoplifting Detection System...")
        
        # Object Detection
        print("  Loading YOLO detector...")
        self.detector = YOLODetector(
            model_path=config['detection']['model_path'],
            conf_threshold=config['detection']['confidence'],
            device=config['device']
        )
        
        # Object Tracking
        print("  Loading tracker...")
        self.tracker = ObjectTracker(
            tracker_type=config['tracking']['type'],
            max_age=config['tracking']['max_age']
        )
        
        # Action Recognition Buffer
        print("  Initializing action buffer...")
        self.action_buffer = ActionBuffer(
            clip_length=config['action']['clip_length'],
            frame_sample_rate=config['action']['sample_rate'],
            input_size=tuple(config['action']['input_size'])
        )
        
        # Action Recognition Model
        print("  Loading action recognition model...")
        self.action_model = X3D_M(
            num_classes=config['action']['num_classes'],
            device=config['device']
        )
        
        # Behavior Engine
        print("  Loading behavior engine...")
        self.behavior_engine = BehaviorEngine(
            rules_path=config['behavior']['rules_path'],
            threshold=config['behavior']['alert_threshold']
        )
        
        # Alert Manager
        print("  Loading alert manager...")
        self.alert_manager = AlertManager(
            config_path=config['alerts']['config_path']
        )
        
        # Track history
        self.track_history = {}
        self.frame_buffers = {}  # Store frames for video evidence
        
        # Performance metrics
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        print("✅ System initialized successfully!\n")
    
    def process_frame(self, frame: np.ndarray, camera_id: str) -> Dict:
        """
        Process single frame through complete pipeline
        
        Args:
            frame: Input frame [H, W, 3]
            camera_id: Camera identifier
        
        Returns:
            Processing results including alerts
        """
        frame_start = time.time()
        
        # Step 1: Object Detection
        detections = self.detector.detect(frame)
        
        # Step 2: Multi-Object Tracking
        tracks = self.tracker.update(detections, frame)
        
        # Step 3: Action Recognition & Behavior Analysis
        actions_detected = {}
        alerts = []
        
        for track in tracks:
            if track['class'] != 'person':
                continue
            
            track_id = track['track_id']
            bbox = track['bbox']
            
            # Initialize track history
            if track_id not in self.track_history:
                self.track_history[track_id] = {
                    'actions': [],
                    'behavior_score': 0,
                    'start_time': time.time(),
                    'last_action_time': time.time(),
                    'zones_visited': [],
                    'trajectory': deque(maxlen=100)
                }
                self.frame_buffers[track_id] = deque(maxlen=100)
            
            # Crop person
            x1, y1, x2, y2 = bbox
            person_crop = frame[y1:y2, x1:x2]
            
            # Store frame for evidence
            self.frame_buffers[track_id].append(frame.copy())
            
            # Update trajectory
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            self.track_history[track_id]['trajectory'].append(center)
            
            # Add to action buffer
            is_ready = self.action_buffer.add_frame(track_id, person_crop)
            
            # Run action recognition when ready
            # Run action recognition when ready
            if is_ready:
                clip = self.action_buffer.get_clip(track_id)
                
                if clip is not None:
                    # Predict action
                    action_result = self.action_model.predict(clip)
                    
                    # Add timestamp
                    action_result['timestamp'] = time.time()
                    
                    # Store action in history BEFORE evaluation
                    self.track_history[track_id]['actions'].append(action_result)
                    actions_detected[track_id] = action_result
                    
                    # Build context
                    context = self._build_context(track, detections, camera_id)
                    
                    # Behavior analysis
                    behavior_result = self.behavior_engine.evaluate(
                        track_history=self.track_history[track_id],
                        current_action=action_result,
                        context=context
                    )
                    
                    # Update behavior score
                    self.track_history[track_id]['behavior_score'] += behavior_result['score_delta']
                    
                    # Update last action time
                    self.track_history[track_id]['last_action_time'] = time.time()
                    
                    # Ensure score doesn't go negative
                    if self.track_history[track_id]['behavior_score'] < 0:
                        self.track_history[track_id]['behavior_score'] = 0
                    
                    # Check if alert threshold exceeded
                    if (behavior_result['risk_level'] in ['HIGH', 'CRITICAL'] and
                        self.track_history[track_id]['behavior_score'] >= self.config['behavior']['alert_threshold']):
                        
                        # Create alert
                        alert = self.alert_manager.create_alert(
                            track_id=track_id,
                            camera_id=camera_id,
                            behavior_score=self.track_history[track_id]['behavior_score'],
                            evidence={
                                'actions': self.track_history[track_id]['actions'][-5:],
                                'frames': list(self.frame_buffers[track_id])[-30:],
                                'bbox': bbox
                            },
                            reason=behavior_result['reason'],
                            risk_level=behavior_result['risk_level']
                        )
                        
                        if alert:
                            alerts.append(alert)
                            
                            # Reset score after alert (configurable)
                            if self.config['behavior'].get('reset_after_alert', True):
                                self.track_history[track_id]['behavior_score'] = 0
        
        # Cleanup old tracks
        self._cleanup_old_tracks()
        
        # Update FPS
        self._update_fps()
        
        # Create annotated frame
        annotated_frame = self._draw_annotations(
            frame.copy(),
            tracks,
            actions_detected
        )
        
        processing_time = (time.time() - frame_start) * 1000
        
        return {
            'frame': annotated_frame,
            'detections': detections,
            'tracks': tracks,
            'actions': actions_detected,
            'alerts': alerts,
            'fps': self.fps,
            'processing_time_ms': processing_time,
            'active_tracks': len(self.track_history)
        }
    
    def _build_context(self, track: Dict, detections: List[Dict], camera_id: str) -> Dict:
        """Build contextual information"""
        
        bbox = track['bbox']
        
        # Find nearby objects
        nearby_objects = []
        for det in detections:
            if det['class'] in ['product', 'shelf', 'bag', 'cart']:
                if self._is_nearby(bbox, det['bbox']):
                    nearby_objects.append(det)
        
        # Get zone (simplified - in production use config)
        zone = self._get_zone(bbox, camera_id)
        
        track_id = track['track_id']
        duration = time.time() - self.track_history[track_id]['start_time']
        
        return {
            'nearby_objects': nearby_objects,
            'zone': zone,
            'camera_id': camera_id,
            'track_duration': duration
        }
    
    def _is_nearby(self, bbox1: List[int], bbox2: List[int], threshold: int = 150) -> bool:
        """Check if bboxes are nearby"""
        c1 = ((bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2)
        c2 = ((bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2)
        
        dist = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
        return dist < threshold
    
    def _get_zone(self, bbox: List[int], camera_id: str) -> str:
        """Determine zone (simplified)"""
        # In production, use zone polygons from config
        center_x = (bbox[0] + bbox[2]) / 2
        
        # Simple left/middle/right zones
        frame_width = 1280  # Assume 1280x720
        
        if center_x < frame_width / 3:
            return 'aisle'
        elif center_x > 2 * frame_width / 3:
            return 'exit'
        else:
            return 'checkout'
    
    def _cleanup_old_tracks(self):
        """Remove inactive tracks"""
        current_time = time.time()
        max_age = self.config['tracking']['max_age']
        
        to_remove = []
        for track_id, history in self.track_history.items():
            if current_time - history['start_time'] > max_age:
                to_remove.append(track_id)
        
        for track_id in to_remove:
            del self.track_history[track_id]
            del self.frame_buffers[track_id]
            self.action_buffer.clear_track(track_id)
    
    def _update_fps(self):
        """Update FPS counter"""
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        
        if elapsed > 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = time.time()
    
    def _draw_annotations(self,
                         frame: np.ndarray,
                         tracks: List[Dict],
                         actions: Dict) -> np.ndarray:
        """Draw bounding boxes and labels"""
        
        for track in tracks:
            if track['class'] != 'person':
                continue
            
            track_id = track['track_id']
            bbox = track['bbox']
            
            # SAFETY CHECK: Skip if track not in history yet
            if track_id not in self.track_history:
                # Draw basic bbox for new track
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 255, 0), 2)
                cv2.putText(frame, f"ID:{track_id} [NEW]", (bbox[0], bbox[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                continue
            
            # Get behavior score safely
            score = self.track_history[track_id].get('behavior_score', 0)
            
            # Color based on risk
            if score >= 100:
                color = (0, 0, 255)  # Red - CRITICAL
                risk_label = "CRITICAL"
            elif score >= 70:
                color = (0, 140, 255)  # Orange - HIGH
                risk_label = "HIGH"
            elif score >= 40:
                color = (0, 255, 255)  # Yellow - MEDIUM
                risk_label = "MEDIUM"
            else:
                color = (0, 255, 0)  # Green - NORMAL
                risk_label = "NORMAL"
            
            # Draw bbox
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
            
            # Draw label
            label = f"ID:{track_id} Score:{score:.0f} [{risk_label}]"
            cv2.putText(frame, label, (bbox[0], bbox[1] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw action if available
            if track_id in actions:
                action = actions[track_id]['action']
                conf = actions[track_id]['confidence']
                action_label = f"{action} ({conf:.2f})"
                
                cv2.putText(frame, action_label, (bbox[0], bbox[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw FPS and system info
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Tracks: {len(self.track_history)}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
    
    def get_statistics(self) -> Dict:
        """Get system statistics"""
        
        # Safely get track scores
        track_scores = {}
        for track_id, history in self.track_history.items():
            track_scores[track_id] = history.get('behavior_score', 0)
        
        return {
            'active_tracks': len(self.track_history),
            'fps': self.fps,
            'alert_stats': self.alert_manager.get_statistics(),
            'track_scores': track_scores
        }












