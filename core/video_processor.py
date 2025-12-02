import cv2
import numpy as np
from collections import deque
from typing import Dict, List, Tuple
import time
import threading
from queue import Queue

from models.detection.yolo_detector import YOLODetector
from models.detection.tracker import ObjectTracker
from models.action.slowfast_model import SlowFastModel
from core.behavior_engine import BehaviorEngine
from core.alert_manager import AlertManager
from utils.video_stream import VideoStream


class ShopliftingDetectionPipeline:
    """
    Main pipeline orchestrator - runs the complete detection system
    """
    
    def __init__(self, config: dict):
        self.config = config
        
        # Initialize components
        self.detector = YOLODetector(
            model_path=config['detection']['model_path'],
            conf_threshold=config['detection']['confidence'],
            device=config['device']
        )
        
        self.tracker = ObjectTracker(
            tracker_type=config['tracking']['type'],  # 'bytetrack' or 'deepsort'
            max_age=config['tracking']['max_age']
        )
        
        self.action_model = SlowFastModel(
            model_path=config['action']['model_path'],
            clip_length=config['action']['clip_length'],  # e.g., 32 frames
            device=config['device']
        )
        
        self.behavior_engine = BehaviorEngine(
            rules_path=config['behavior']['rules_path'],
            threshold=config['behavior']['alert_threshold']
        )
        
        self.alert_manager = AlertManager(
            config=config['alerts']
        )
        
        # Frame buffers for temporal processing
        self.frame_buffers = {}  # {track_id: deque of frames}
        self.track_history = {}   # {track_id: behavior history}
        
        # Performance monitoring
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
    def process_frame(self, frame: np.ndarray, camera_id: str) -> Dict:
        """
        Process a single frame through the entire pipeline
        
        Returns:
            Dict containing detections, tracks, actions, and alerts
        """
        start_time = time.time()
        
        # Step 1: Object Detection (YOLOv10)
        detections = self.detector.detect(frame)
        # detections: List of {class, bbox, confidence, features}
        
        # Step 2: Multi-Object Tracking
        tracks = self.tracker.update(detections, frame)
        # tracks: List of {track_id, bbox, class, features}
        
        # Step 3: Update frame buffers for each tracked person
        actions_detected = {}
        alerts = []
        
        for track in tracks:
            if track['class'] != 'person':
                continue
                
            track_id = track['track_id']
            
            # Initialize buffer if new track
            if track_id not in self.frame_buffers:
                self.frame_buffers[track_id] = deque(
                    maxlen=self.config['action']['clip_length']
                )
                self.track_history[track_id] = {
                    'actions': [],
                    'objects_held': [],
                    'zones_visited': [],
                    'behavior_score': 0,
                    'start_time': time.time()
                }
            
            # Add current frame crop to buffer
            bbox = track['bbox']
            person_crop = self._crop_bbox(frame, bbox)
            self.frame_buffers[track_id].append(person_crop)
            
            # Step 4: Action Recognition (when buffer is full)
            if len(self.frame_buffers[track_id]) == self.config['action']['clip_length']:
                # Stack frames for action model
                clip = np.stack(list(self.frame_buffers[track_id]))
                
                # Run action recognition
                action_result = self.action_model.predict(clip)
                # action_result: {action: 'concealing', confidence: 0.87}
                
                actions_detected[track_id] = action_result
                
                # Update track history
                self.track_history[track_id]['actions'].append({
                    'action': action_result['action'],
                    'confidence': action_result['confidence'],
                    'timestamp': time.time()
                })
                
            # Step 5: Behavior Scoring
            if track_id in actions_detected:
                # Get context: nearby objects, zone, etc.
                context = self._build_context(track, detections, camera_id)
                
                # Calculate behavior score
                score_update = self.behavior_engine.evaluate(
                    track_history=self.track_history[track_id],
                    current_action=actions_detected[track_id],
                    context=context
                )
                
                self.track_history[track_id]['behavior_score'] += score_update['score_delta']
                
                # Step 6: Alert Generation
                if self.track_history[track_id]['behavior_score'] > self.config['behavior']['alert_threshold']:
                    alert = self.alert_manager.create_alert(
                        track_id=track_id,
                        camera_id=camera_id,
                        behavior_score=self.track_history[track_id]['behavior_score'],
                        evidence={
                            'actions': self.track_history[track_id]['actions'][-5:],
                            'frames': list(self.frame_buffers[track_id])[-10:],
                            'bbox': track['bbox']
                        },
                        reason=score_update['reason']
                    )
                    alerts.append(alert)
                    
                    # Reset score after alert
                    self.track_history[track_id]['behavior_score'] = 0
        
        # Cleanup old tracks
        self._cleanup_old_tracks()
        
        # Update FPS
        self._update_fps()
        
        processing_time = (time.time() - start_time) * 1000  # ms
        
        return {
            'detections': detections,
            'tracks': tracks,
            'actions': actions_detected,
            'alerts': alerts,
            'fps': self.current_fps,
            'processing_time_ms': processing_time,
            'frame_with_overlay': self._draw_overlay(frame, tracks, actions_detected)
        }
    
    def _crop_bbox(self, frame: np.ndarray, bbox: List[int]) -> np.ndarray:
        """Crop and resize bbox region"""
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        # Resize to model input size
        crop = cv2.resize(crop, (224, 224))
        return crop
    
    def _build_context(self, track: Dict, all_detections: List[Dict], camera_id: str) -> Dict:
        """Build contextual information for behavior engine"""
        bbox = track['bbox']
        x1, y1, x2, y2 = bbox
        
        # Find nearby objects
        nearby_objects = []
        for det in all_detections:
            if det['class'] in ['product', 'shelf', 'bag', 'cart']:
                # Check if object is near the person
                det_bbox = det['bbox']
                if self._is_nearby(bbox, det_bbox):
                    nearby_objects.append(det)
        
        # Determine zone (checkout, aisle, entrance, exit)
        zone = self._get_zone(bbox, camera_id)
        
        return {
            'nearby_objects': nearby_objects,
            'zone': zone,
            'camera_id': camera_id,
            'track_duration': time.time() - self.track_history[track['track_id']]['start_time']
        }
    
    def _is_nearby(self, bbox1: List[int], bbox2: List[int], threshold: int = 100) -> bool:
        """Check if two bboxes are nearby"""
        # Calculate center points
        c1_x = (bbox1[0] + bbox1[2]) / 2
        c1_y = (bbox1[1] + bbox1[3]) / 2
        c2_x = (bbox2[0] + bbox2[2]) / 2
        c2_y = (bbox2[1] + bbox2[3]) / 2
        
        # Euclidean distance
        dist = np.sqrt((c1_x - c2_x)**2 + (c1_y - c2_y)**2)
        return dist < threshold
    
    def _get_zone(self, bbox: List[int], camera_id: str) -> str:
        """Determine which zone the person is in"""
        # Load zone definitions from config
        zones = self.config['cameras'][camera_id].get('zones', {})
        
        # Calculate bbox center
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        # Check which zone contains this point
        for zone_name, zone_polygon in zones.items():
            if self._point_in_polygon((center_x, center_y), zone_polygon):
                return zone_name
        
        return 'unknown'
    
    def _point_in_polygon(self, point: Tuple[float, float], polygon: List[Tuple[int, int]]) -> bool:
        """Ray casting algorithm for point in polygon"""
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def _cleanup_old_tracks(self):
        """Remove tracks that haven't been seen recently"""
        current_time = time.time()
        max_age = self.config['tracking']['max_age']
        
        tracks_to_remove = []
        for track_id, history in self.track_history.items():
            if current_time - history['start_time'] > max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.frame_buffers[track_id]
            del self.track_history[track_id]
    
    def _update_fps(self):
        """Calculate current FPS"""
        self.fps_counter += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed > 1.0:  # Update every second
            self.current_fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_start_time = time.time()
    
    def _draw_overlay(self, frame: np.ndarray, tracks: List[Dict], actions: Dict) -> np.ndarray:
        """Draw bounding boxes, track IDs, and action labels"""
        overlay = frame.copy()
        
        for track in tracks:
            if track['class'] != 'person':
                continue
                
            bbox = track['bbox']
            track_id = track['track_id']
            
            # Color based on behavior score
            score = self.track_history[track_id]['behavior_score']
            if score > 80:
                color = (0, 0, 255)  # Red - high risk
            elif score > 50:
                color = (0, 165, 255)  # Orange - medium risk
            else:
                color = (0, 255, 0)  # Green - normal
            
            # Draw bbox
            cv2.rectangle(overlay, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw track ID and score
            label = f"ID:{track_id} Score:{score:.0f}"
            cv2.putText(overlay, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw action if available
            if track_id in actions:
                action_label = f"{actions[track_id]['action']}"
                cv2.putText(overlay, action_label, (bbox[0], bbox[3] + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Draw FPS
        cv2.putText(overlay, f"FPS: {self.current_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return overlay


class MultiCameraPipeline:
    """
    Manages multiple camera streams in parallel
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.pipelines = {}
        self.streams = {}
        self.threads = {}
        self.running = False
        
    def start(self):
        """Start processing all camera streams"""
        self.running = True
        
        for camera_id, camera_config in self.config['cameras'].items():
            # Create pipeline for this camera
            self.pipelines[camera_id] = ShopliftingDetectionPipeline(self.config)
            
            # Create video stream
            self.streams[camera_id] = VideoStream(
                source=camera_config['rtsp_url'],
                queue_size=camera_config.get('queue_size', 128)
            )
            self.streams[camera_id].start()
            
            # Start processing thread
            thread = threading.Thread(
                target=self._process_camera,
                args=(camera_id,),
                daemon=True
            )
            self.threads[camera_id] = thread
            thread.start()
        
        print(f"Started {len(self.pipelines)} camera pipelines")
    
    def _process_camera(self, camera_id: str):
        """Process frames from a single camera"""
        pipeline = self.pipelines[camera_id]
        stream = self.streams[camera_id]
        
        while self.running:
            if not stream.more():
                time.sleep(0.01)
                continue
            
            frame = stream.read()
            if frame is None:
                continue
            
            # Process through pipeline
            result = pipeline.process_frame(frame, camera_id)
            
            # Handle alerts
            if result['alerts']:
                for alert in result['alerts']:
                    print(f"[ALERT] Camera {camera_id}: {alert}")
                    # Send to alert manager, webhook, etc.
        
    def stop(self):
        """Stop all camera processing"""
        self.running = False
        
        for stream in self.streams.values():
            stream.stop()
        
        for thread in self.threads.values():
            thread.join(timeout=5)
        
        print("All pipelines stopped")