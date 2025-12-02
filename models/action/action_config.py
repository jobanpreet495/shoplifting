"""
Action class definitions for shoplifting detection
"""

# Action classes specific to retail/shoplifting detection
SHOPLIFTING_ACTIONS = {
    0: 'normal_walking',
    1: 'browsing',
    2: 'picking_item',
    3: 'examining_item',
    4: 'putting_back',
    5: 'concealing',          # ⚠️ Suspicious
    6: 'looking_around',      # ⚠️ Suspicious (nervousness)
    7: 'hand_in_pocket',      # ⚠️ Suspicious
    8: 'hand_in_bag',         # ⚠️ Suspicious
    9: 'quick_grab',          # ⚠️ Suspicious
    10: 'loitering',          # ⚠️ Suspicious
    11: 'checkout',
    12: 'exiting'
}

# Suspicious action indicators (used for scoring)
SUSPICIOUS_ACTIONS = {
    'concealing': 60,        # High risk
    'hand_in_pocket': 40,
    'hand_in_bag': 50,
    'quick_grab': 45,
    'looking_around': 25,    # Moderate risk
    'loitering': 20
}

# Normal actions (reduce score)
NORMAL_ACTIONS = {
    'browsing': -5,
    'examining_item': -5,
    'putting_back': -10,
    'checkout': -30
}

# Action to ID mapping
ACTION_TO_ID = {v: k for k, v in SHOPLIFTING_ACTIONS.items()}
ID_TO_ACTION = SHOPLIFTING_ACTIONS