"""
Behavior Engine - The Secret Sauce
Combines actions, context, and temporal patterns to detect shoplifting
"""

import yaml
import time
import numpy as np
from typing import Dict, List, Optional
from collections import deque
from datetime import datetime


class BehaviorEngine:
    """
    Analyzes behavior patterns and assigns suspicion scores
    """
    
    def __init__(self, rules_path: str, threshold: int = 100):
        """
        Args:
            rules_path: Path to behavior_rules.yaml
            threshold: Alert threshold score
        """
        # Load rules
        with open(rules_path, 'r') as f:
            self.rules = yaml.safe_load(f)
        
        self.alert_threshold = threshold
        
        # Extract rules
        self.action_scores = self.rules['action_scores']
        self.context_modifiers = self.rules['context_modifiers']
        self.patterns = self.rules['patterns']
        self.thresholds = self.rules['thresholds']
        self.decay_config = self.rules['score_decay']
        
    def evaluate(self, 
                 track_history: Dict,
                 current_action: Dict,
                 context: Dict) -> Dict:
        """
        Evaluate behavior and return score update
        
        Args:
            track_history: Historical data for this track
            current_action: Latest action detected {action, confidence, timestamp}
            context: Contextual information {zone, nearby_objects, etc.}
        
        Returns:
            {
                'score_delta': int,
                'reason': str,
                'risk_level': str,
                'pattern_detected': Optional[str]
            }
        """
        action_name = current_action['action']
        confidence = current_action['confidence']
        
        # Base score from action
        base_score = self.action_scores.get(action_name, 0)
        
        # Apply confidence weighting
        weighted_score = base_score * confidence
        
        # Apply context modifiers
        modified_score = self._apply_context_modifiers(
            weighted_score, 
            action_name, 
            context
        )
        
        # Check for behavioral patterns
        pattern_score, pattern_name = self._check_patterns(
            track_history,
            current_action
        )
        
        # Combine scores
        total_score = modified_score + pattern_score
        
        # Apply decay to existing score
        decayed_score = self._apply_score_decay(
            track_history,
            current_action
        )
        
        final_score = total_score - decayed_score
        
        # Determine risk level
        new_total = track_history.get('behavior_score', 0) + final_score
        risk_level = self._get_risk_level(new_total)
        
        # Build reason string
        reason = self._build_reason(
            action_name,
            base_score,
            modified_score,
            pattern_name,
            context
        )
        
        return {
            'score_delta': int(final_score),
            'reason': reason,
            'risk_level': risk_level,
            'pattern_detected': pattern_name,
            'breakdown': {
                'base_score': base_score,
                'confidence_weighted': weighted_score,
                'context_modified': modified_score,
                'pattern_bonus': pattern_score,
                'decay': -decayed_score
            }
        }
    
    def _apply_context_modifiers(self,
                                  score: float,
                                  action: str,
                                  context: Dict) -> float:
        """Apply context-based score modifiers"""
        
        modified_score = score
        
        # Zone modifier
        zone = context.get('zone', 'unknown')
        if zone in self.context_modifiers['zone']:
            zone_mods = self.context_modifiers['zone'][zone]
            if action in zone_mods:
                multiplier = zone_mods[action]
                modified_score *= multiplier
        
        # Near product modifier
        nearby_objects = context.get('nearby_objects', [])
        has_nearby_products = any(
            obj['class'] == 'product' for obj in nearby_objects
        )
        
        if has_nearby_products and action in self.context_modifiers['near_product']:
            multiplier = self.context_modifiers['near_product'][action]
            modified_score *= multiplier
        
        return modified_score
    
    def _check_patterns(self,
                        track_history: Dict,
                        current_action: Dict) -> tuple:
        """
        Check if action sequence matches known shoplifting patterns
        
        Returns:
            (pattern_score, pattern_name)
        """
        actions = track_history.get('actions', [])
        
        if len(actions) < 2:
            return 0, None
        
        # Add current action to check
        recent_actions = actions[-5:] + [current_action]
        
        # Check each pattern
        for pattern_name, pattern_config in self.patterns.items():
            sequence = pattern_config['sequence']
            time_window = pattern_config['time_window']
            score = pattern_config['score']
            
            # Check if sequence matches
            if self._sequence_matches(recent_actions, sequence, time_window):
                return score, pattern_name
        
        return 0, None
    
    def _sequence_matches(self,
                         actions: List[Dict],
                         sequence: List[str],
                         time_window: float) -> bool:
        """Check if action sequence matches pattern within time window"""
        
        if len(actions) < len(sequence):
            return False
        
        # Look for sequence in recent actions
        for i in range(len(actions) - len(sequence) + 1):
            window = actions[i:i + len(sequence)]
            
            # Check if actions match
            action_names = [a['action'] for a in window]
            if action_names == sequence:
                # Check time window
                time_span = window[-1]['timestamp'] - window[0]['timestamp']
                if time_span <= time_window:
                    return True
        
        return False
    
    def _apply_score_decay(self,
                          track_history: Dict,
                          current_action: Dict) -> float:
        """
        Apply score decay over time
        Score decreases when person shows normal behavior or time passes
        
        Args:
            track_history: Track history dict
            current_action: Current action dict with timestamp
        
        Returns:
            Decay amount (positive value to subtract from score)
        """
        
        if not self.decay_config['enabled']:
            return 0.0
        
        # Get last action time from history
        actions = track_history.get('actions', [])
        
        if len(actions) == 0:
            return 0.0
        
        last_action_time = actions[-1]['timestamp']
        current_time = current_action['timestamp']
        
        # Calculate time since last action
        time_elapsed = current_time - last_action_time
        
        # Base decay amount
        decay_rate = self.decay_config['decay_rate']
        decay_amount = time_elapsed * decay_rate
        
        # Extra decay if current action is normal
        if (self.decay_config['decay_after_normal_action'] and
            current_action['action'] in ['browsing', 'examining_item', 'checkout', 'putting_back']):
            decay_amount *= 1.5
        
        # Ensure decay doesn't make score negative
        current_score = track_history.get('behavior_score', 0)
        decay_amount = min(decay_amount, current_score)
        
        return decay_amount
    
    def _get_risk_level(self, score: float) -> str:
        """Determine risk level from score"""
        
        if score >= self.thresholds['critical_risk']:
            return 'CRITICAL'
        elif score >= self.thresholds['high_risk']:
            return 'HIGH'
        elif score >= self.thresholds['medium_risk']:
            return 'MEDIUM'
        elif score >= self.thresholds['low_risk']:
            return 'LOW'
        else:
            return 'NORMAL'
    
    def _build_reason(self,
                     action: str,
                     base_score: float,
                     modified_score: float,
                     pattern: Optional[str],
                     context: Dict) -> str:
        """Build human-readable reason string"""
        
        reasons = []
        
        # Action reason
        if base_score > 0:
            reasons.append(f"Detected '{action}' action")
        elif base_score < 0:
            reasons.append(f"Normal '{action}' behavior")
        
        # Context reasons
        if modified_score > base_score * 1.2:  # Significant modifier
            zone = context.get('zone', 'unknown')
            reasons.append(f"in {zone} zone")
        
        nearby_products = any(
            obj['class'] == 'product' 
            for obj in context.get('nearby_objects', [])
        )
        if nearby_products and base_score > 0:
            reasons.append("near products")
        
        # Pattern reason
        if pattern:
            reasons.append(f"matches '{pattern}' pattern")
        
        return ', '.join(reasons) if reasons else 'Normal behavior'


class AdvancedBehaviorAnalyzer:
    """
    Advanced analyzer with ML-based scoring (future enhancement)
    """
    
    def __init__(self):
        self.behavior_model = None  # Placeholder for ML model
        
    def analyze_trajectory(self, trajectory: List) -> Dict:
        """Analyze movement trajectory for suspicious patterns"""
        
        if len(trajectory) < 10:
            return {'suspicion': 0, 'pattern': 'insufficient_data'}
        
        # Calculate trajectory features
        positions = np.array(trajectory)
        
        # Feature 1: Looping behavior (returning to same area)
        uniqueness = len(np.unique(positions, axis=0)) / len(positions)
        
        # Feature 2: Erratic movement
        velocities = np.diff(positions, axis=0)
        avg_velocity = np.mean(np.linalg.norm(velocities, axis=1))
        velocity_variance = np.var(np.linalg.norm(velocities, axis=1))
        
        # Feature 3: Dwell time in areas
        # (simplified - in production, use zone-based analysis)
        
        # Simple heuristic scoring
        suspicion = 0
        
        if uniqueness < 0.3:  # Lots of repetition
            suspicion += 20
        
        if velocity_variance > avg_velocity * 2:  # Erratic
            suspicion += 15
        
        return {
            'suspicion': suspicion,
            'pattern': 'looping' if uniqueness < 0.3 else 'normal',
            'features': {
                'trajectory_uniqueness': uniqueness,
                'avg_velocity': avg_velocity,
                'velocity_variance': velocity_variance
            }
        }