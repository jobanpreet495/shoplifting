from typing import List, Dict
import numpy as np
from collections import deque


# ByteTrack implementation (simplified)
class ObjectTracker:
    """
    Multi-object tracking using ByteTrack algorithm
    Maintains track IDs across frames
    """
    
    def __init__(self, tracker_type: str = 'bytetrack', max_age: int = 30):
        self.tracker_type = tracker_type
        self.max_age = max_age
        
        self.tracks = {}  # {track_id: track_info}
        self.next_track_id = 1
        self.frame_count = 0
        
    def update(self, detections: List[Dict], frame: np.ndarray) -> List[Dict]:
        """
        Update tracks with new detections
        
        Returns:
            List of active tracks with IDs
        """
        self.frame_count += 1
        
        if not detections:
            # Age out tracks
            self._age_tracks()
            return list(self.tracks.values())
        
        # Separate detections by class
        person_detections = [d for d in detections if d['class'] == 'person']
        
        if not person_detections:
            self._age_tracks()
            return list(self.tracks.values())
        
        # Match detections to existing tracks
        matched_tracks, unmatched_detections = self._match_detections(person_detections)
        
        # Update matched tracks
        for track_id, detection in matched_tracks:
            self.tracks[track_id].update({
                'bbox': detection['bbox'],
                'confidence': detection['confidence'],
                'features': detection['features'],
                'age': 0,
                'hits': self.tracks[track_id]['hits'] + 1,
                'last_seen': self.frame_count
            })
        
        # Create new tracks for unmatched detections
        for detection in unmatched_detections:
            track_id = self.next_track_id
            self.next_track_id += 1
            
            self.tracks[track_id] = {
                'track_id': track_id,
                'bbox': detection['bbox'],
                'confidence': detection['confidence'],
                'features': detection['features'],
                'class': 'person',
                'age': 0,
                'hits': 1,
                'last_seen': self.frame_count,
                'trajectory': deque(maxlen=30)
            }
            self.tracks[track_id]['trajectory'].append(detection['bbox'])
        
        # Age and remove old tracks
        self._age_tracks()
        
        return list(self.tracks.values())
    
    def _match_detections(self, detections: List[Dict]) -> tuple:
        """
        Match detections to existing tracks using IoU + appearance features
        """
        if not self.tracks:
            return [], detections
        
        # Calculate cost matrix (IoU + appearance distance)
        track_ids = list(self.tracks.keys())
        cost_matrix = np.zeros((len(track_ids), len(detections)))
        
        for i, track_id in enumerate(track_ids):
            track_bbox = self.tracks[track_id]['bbox']
            track_features = self.tracks[track_id]['features']
            
            for j, det in enumerate(detections):
                det_bbox = det['bbox']
                det_features = det['features']
                
                # IoU cost
                iou = self._calculate_iou(track_bbox, det_bbox)
                
                # Appearance cost (cosine distance)
                if track_features is not None and det_features is not None:
                    appearance_cost = 1 - self._cosine_similarity(track_features, det_features)
                else:
                    appearance_cost = 0.5
                
                # Combined cost (lower is better)
                cost_matrix[i, j] = 0.7 * (1 - iou) + 0.3 * appearance_cost
        
        # Hungarian algorithm for optimal matching
        matches, unmatched_track_indices, unmatched_det_indices = self._hungarian_matching(
            cost_matrix, iou_threshold=0.5
        )
        
        matched_tracks = [(track_ids[i], detections[j]) for i, j in matches]
        unmatched_detections = [detections[i] for i in unmatched_det_indices]
        
        return matched_tracks, unmatched_detections
    
    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Intersection area
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Union area
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _cosine_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Calculate cosine similarity between feature vectors"""
        dot_product = np.dot(feat1, feat2)
        norm1 = np.linalg.norm(feat1)
        norm2 = np.linalg.norm(feat2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _hungarian_matching(self, cost_matrix: np.ndarray, iou_threshold: float = 0.5):
        """
        Simplified Hungarian algorithm
        In production, use scipy.optimize.linear_sum_assignment
        """
        from scipy.optimize import linear_sum_assignment
        
        # Filter matches by cost threshold
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matches = []
        unmatched_tracks = []
        unmatched_detections = list(range(cost_matrix.shape[1]))
        
        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] < (1 - iou_threshold):  # Cost < threshold means good match
                matches.append((i, j))
                if j in unmatched_detections:
                    unmatched_detections.remove(j)
            else:
                unmatched_tracks.append(i)
        
        # Find unmatched tracks
        matched_track_indices = [m[0] for m in matches]
        unmatched_tracks = [i for i in range(cost_matrix.shape[0]) if i not in matched_track_indices]
        
        return matches, unmatched_tracks, unmatched_detections
    
    def _age_tracks(self):
        """Increment age and remove old tracks"""
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            if self.frame_count - track['last_seen'] > 0:
                track['age'] += 1
            
            # Remove if too old
            if track['age'] > self.max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]