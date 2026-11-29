"""Project-wide constants: paths, seed, class order and feature lists."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
PRED_DIR = ROOT / "results" / "predictions"   # test-set predictions + probabilities per model
MODEL_DIR = ROOT / "models"

CLEAN_CSV = DATA_PROC / "players_clean.csv"
SPLIT_JSON = DATA_PROC / "split.json"

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# --- Target: 11 outfield positions, in pitch order (defense -> attack) -------
POSITIONS = ["CB", "LB", "RB", "CDM", "CM", "CAM", "LM", "RM", "LW", "RW", "ST"]
POSITION_NAMES = {
    "CB": "Center Back", "LB": "Left Back", "RB": "Right Back",
    "CDM": "Defensive Mid", "CM": "Central Mid", "CAM": "Attacking Mid",
    "LM": "Left Mid", "RM": "Right Mid",
    "LW": "Left Wing", "RW": "Right Wing", "ST": "Striker",
}
# Line of each position: used only for colouring and error analysis, never as a target.
LINES = ["Defense", "Midfield", "Attack"]
LINE_OF = {
    "CB": "Defense", "LB": "Defense", "RB": "Defense",
    "CDM": "Midfield", "CM": "Midfield", "CAM": "Midfield", "LM": "Midfield", "RM": "Midfield",
    "LW": "Attack", "RW": "Attack", "ST": "Attack",
}
# Left/right mirror pairs (skills are side-symmetric; only footedness differs).
MIRROR = {"LB": "RB", "RB": "LB", "LM": "RM", "RM": "LM", "LW": "RW", "RW": "LW"}

# --- Features (41) ------------------------------------------------------------
DETAILED = [  # 29 detailed skill attributes
    "Acceleration", "Sprint Speed",
    "Positioning", "Finishing", "Shot Power", "Long Shots", "Volleys", "Penalties",
    "Vision", "Crossing", "Free Kick Accuracy", "Short Passing", "Long Passing", "Curve",
    "Dribbling", "Agility", "Balance", "Reactions", "Ball Control", "Composure",
    "Interceptions", "Heading Accuracy", "Def Awareness", "Standing Tackle", "Sliding Tackle",
    "Jumping", "Stamina", "Strength", "Aggression",
]
MAIN = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]  # 6 face-card ratings
PHYSICAL = ["Weak Foot", "Skill Moves", "Left Footed", "Height", "Weight", "Age"]
FEATURES = DETAILED + MAIN + PHYSICAL
assert len(FEATURES) == 41

# Which main rating each detailed skill belongs to (for grouping in plots).
SKILL_GROUP = {
    **dict.fromkeys(["Acceleration", "Sprint Speed"], "Pace"),
    **dict.fromkeys(["Positioning", "Finishing", "Shot Power", "Long Shots", "Volleys",
                     "Penalties"], "Shooting"),
    **dict.fromkeys(["Vision", "Crossing", "Free Kick Accuracy", "Short Passing",
                     "Long Passing", "Curve"], "Passing"),
    **dict.fromkeys(["Dribbling", "Agility", "Balance", "Reactions", "Ball Control",
                     "Composure"], "Dribbling"),
    **dict.fromkeys(["Interceptions", "Heading Accuracy", "Def Awareness",
                     "Standing Tackle", "Sliding Tackle"], "Defending"),
    **dict.fromkeys(["Jumping", "Stamina", "Strength", "Aggression"], "Physical"),
    **dict.fromkeys(MAIN, "Main rating"),
    **dict.fromkeys(PHYSICAL, "Physical / technical"),
}

# Columns that must never be used as classification inputs (they leak the position).
LEAKY = ["OVR", "Alternative positions", "PlayStyles", "Team", "League", "Nation"]
