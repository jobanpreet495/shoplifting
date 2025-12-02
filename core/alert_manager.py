"""
Alert Manager - Generates and dispatches alerts
"""

import yaml
import time
import uuid
import os
import cv2
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import deque
import json


class AlertManager:
    """
    Manages alert generation, deduplication, and dispatch
    """
    
    def __init__(self, config_path: str = 'config/alert_config.yaml'):
        """
        Args:
            config_path: Path to alert configuration
        """
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.settings = self.config['settings']
        self.channels = self.config['channels']
        self.evidence_config = self.config['evidence']
        
        # Alert tracking
        self.recent_alerts = {}  # {track_id: last_alert_time}
        self.alert_history = deque(maxlen=1000)
        
        # Create evidence directory
        os.makedirs(self.evidence_config['storage_path'], exist_ok=True)
        
    def create_alert(self,
                     track_id: int,
                     camera_id: str,
                     behavior_score: float,
                     evidence: Dict,
                     reason: str,
                     risk_level: str = 'HIGH') -> Dict:
        """
        Create an alert for suspicious behavior
        
        Args:
            track_id: ID of tracked person
            camera_id: Camera identifier
            behavior_score: Suspicion score
            evidence: Evidence data (frames, actions, etc.)
            reason: Human-readable reason
            risk_level: CRITICAL/HIGH/MEDIUM/LOW
        
        Returns:
            Alert dict or None if deduplicated
        """
        current_time = time.time()
        
        # Check cooldown
        if track_id in self.recent_alerts:
            last_alert = self.recent_alerts[track_id]
            if current_time - last_alert < self.settings['cooldown_period']:
                return None  # Skip due to cooldown
        
        # Create alert
        alert_id = str(uuid.uuid4())[:8]
        
        alert = {
            'alert_id': alert_id,
            'timestamp': datetime.now().isoformat(),
            'track_id': track_id,
            'camera_id': camera_id,
            'behavior_score': behavior_score,
            'risk_level': risk_level,
            'reason': reason,
            'status': 'ACTIVE',
            'evidence': {}
        }
        
        # Save video evidence
        if self.settings['save_video_clip'] and 'frames' in evidence:
            video_path = self._save_video_evidence(
                alert_id,
                evidence['frames'],
                camera_id
            )
            alert['evidence']['video_path'] = video_path
        
        # Save action history
        if 'actions' in evidence:
            alert['evidence']['actions'] = evidence['actions']
        
        # Save bbox
        if 'bbox' in evidence:
            alert['evidence']['bbox'] = evidence['bbox']
        
        # Update tracking
        self.recent_alerts[track_id] = current_time
        self.alert_history.append(alert)
        
        # Dispatch alert
        self._dispatch_alert(alert)
        
        return alert
    
    def _save_video_evidence(self,
                            alert_id: str,
                            frames: List[np.ndarray],
                            camera_id: str) -> str:
        """Save video clip as evidence"""
        
        # Create filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{camera_id}_{alert_id}.mp4"
        filepath = os.path.join(
            self.evidence_config['storage_path'],
            filename
        )
        
        # Video writer
        if len(frames) == 0:
            return None
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(filepath, fourcc, 10.0, (width, height))
        
        # Write frames
        for frame in frames:
            out.write(frame)
        
        out.release()
        
        return filepath
    
    def _dispatch_alert(self, alert: Dict):
        """Send alert through configured channels"""
        
        # Console output
        if self.channels['console']['enabled']:
            self._dispatch_console(alert)
        
        # Webhook (future)
        if self.channels['webhook']['enabled']:
            self._dispatch_webhook(alert)
        
        # Email (future)
        if self.channels['email']['enabled']:
            self._dispatch_email(alert)
        
        # SMS (future)
        if self.channels['sms']['enabled']:
            self._dispatch_sms(alert)
    
    def _dispatch_console(self, alert: Dict):
        """Print alert to console"""
        
        print("\n" + "="*70)
        print(f"🚨 SHOPLIFTING ALERT - {alert['risk_level']}")
        print("="*70)
        print(f"Alert ID: {alert['alert_id']}")
        print(f"Time: {alert['timestamp']}")
        print(f"Camera: {alert['camera_id']}")
        print(f"Track ID: {alert['track_id']}")
        print(f"Suspicion Score: {alert['behavior_score']:.0f}")
        print(f"Reason: {alert['reason']}")
        
        if 'actions' in alert['evidence']:
            print(f"\nRecent Actions:")
            for action in alert['evidence']['actions'][-3:]:
                print(f"  - {action['action']} (confidence: {action['confidence']:.2f})")
        
        if 'video_path' in alert['evidence']:
            print(f"\nEvidence: {alert['evidence']['video_path']}")
        
        print("="*70 + "\n")
    
    def _dispatch_webhook(self, alert: Dict):
        """Send alert via webhook"""
        import requests
        
        url = self.channels['webhook']['url']
        
        # Prepare payload (exclude video frames)
        payload = {
            'alert_id': alert['alert_id'],
            'timestamp': alert['timestamp'],
            'camera_id': alert['camera_id'],
            'track_id': alert['track_id'],
            'score': alert['behavior_score'],
            'risk_level': alert['risk_level'],
            'reason': alert['reason']
        }
        
        try:
            response = requests.post(url, json=payload, timeout=5)
            if response.status_code == 200:
                print(f"✅ Alert sent to webhook: {alert['alert_id']}")
            else:
                print(f"❌ Webhook failed: {response.status_code}")
        except Exception as e:
            print(f"❌ Webhook error: {e}")
    
    def _dispatch_email(self, alert: Dict):
        """Send alert via email (placeholder)"""
        # Implementation with smtplib
        pass
    
    def _dispatch_sms(self, alert: Dict):
        """Send alert via SMS (placeholder)"""
        # Implementation with Twilio
        pass
    
    def get_alert_history(self, 
                         hours: int = 24,
                         risk_level: Optional[str] = None) -> List[Dict]:
        """Get alert history"""
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        filtered = []
        for alert in self.alert_history:
            alert_time = datetime.fromisoformat(alert['timestamp'])
            
            if alert_time >= cutoff_time:
                if risk_level is None or alert['risk_level'] == risk_level:
                    filtered.append(alert)
        
        return filtered
    
    def get_statistics(self) -> Dict:
        """Get alert statistics"""
        
        total = len(self.alert_history)
        
        by_risk = {
            'CRITICAL': 0,
            'HIGH': 0,
            'MEDIUM': 0,
            'LOW': 0
        }
        
        for alert in self.alert_history:
            risk = alert['risk_level']
            if risk in by_risk:
                by_risk[risk] += 1
        
        return {
            'total_alerts': total,
            'by_risk_level': by_risk,
            'active_tracks': len(self.recent_alerts)
        }