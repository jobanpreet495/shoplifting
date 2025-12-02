"""
Action Buffer Manager
Manages temporal frame sequences for action recognition
"""

import numpy as np
from collections import deque
from typing import List, Optional
import cv2


class ActionBuffer:
    """
    Manages frame buffers for temporal action recognition
    Stores clips of frames for each tracked person
    """
    
    def __init__(self, 
                 clip_length: int = 32,
                 frame_sample_rate: int = 2,
                 input_size: tuple = (224, 224)):
        """
        Args:
            clip_length: Number of frames per clip (e.g., 32 frames)
            frame_sample_rate: Sample every N frames (2 = use every 2nd frame)
            input_size: Resize frames to this size
        """
        self.clip_length = clip_length
        self.frame_sample_rate = frame_sample_rate
        self.input_size = input_size
        
        # Store buffers for each track
        self.buffers = {}  # {track_id: deque of frames}
        
    def add_frame(self, track_id: int, frame_crop: np.ndarray) -> bool:
        """
        Add a frame crop to the buffer
        
        Args:
            track_id: Unique ID of the tracked person
            frame_crop: Cropped image of the person [H, W, 3]
            
        Returns:
            True if buffer is now full (ready for inference)
        """
        # Initialize buffer if new track
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.clip_length * self.frame_sample_rate)
        
        # Preprocess frame
        processed_frame = self._preprocess_frame(frame_crop)
        
        # Add to buffer
        self.buffers[track_id].append(processed_frame)
        
        # Check if we have enough frames
        return len(self.buffers[track_id]) >= self.clip_length * self.frame_sample_rate
    
    def get_clip(self, track_id: int) -> Optional[np.ndarray]:
        """
        Get a clip of frames for action recognition
        
        Returns:
            Numpy array of shape [clip_length, H, W, 3] or None if not ready
        """
        if track_id not in self.buffers:
            return None
        
        buffer = self.buffers[track_id]
        
        if len(buffer) < self.clip_length * self.frame_sample_rate:
            return None
        
        # Sample frames at the specified rate
        sampled_frames = [buffer[i] for i in range(0, len(buffer), self.frame_sample_rate)]
        
        # Take last clip_length frames
        clip = sampled_frames[-self.clip_length:]
        
        # Stack into array [T, H, W, C]
        clip_array = np.stack(clip, axis=0)
        
        return clip_array
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess a single frame
        - Resize to input size
        - Normalize (optional, depends on model)
        """
        # Resize
        resized = cv2.resize(frame, self.input_size)
        
        # Convert BGR to RGB (OpenCV uses BGR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        return rgb
    
    def clear_track(self, track_id: int):
        """Remove buffer for a track that's no longer active"""
        if track_id in self.buffers:
            del self.buffers[track_id]
    
    def get_buffer_status(self) -> dict:
        """Get status of all buffers"""
        status = {}
        for track_id, buffer in self.buffers.items():
            status[track_id] = {
                'frames_collected': len(buffer),
                'frames_needed': self.clip_length * self.frame_sample_rate,
                'ready': len(buffer) >= self.clip_length * self.frame_sample_rate
            }
        return status