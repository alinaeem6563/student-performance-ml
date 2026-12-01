"""Central configuration. Change settings HERE, never inside other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # project root, works from any folder
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"

SUBJECT_FILES = {"por": "student-por.csv", "mat": "student-mat.csv"}
DEFAULT_SUBJECT = "por"

RANDOM_STATE = 42                 # ONE seed used everywhere -> reproducible results
TARGET = "G3"
DROP_COLS = ["G1", "G2"]          # leakage: they reveal most of the outcome
PASS_THRESHOLD = 10               # pass/fail cut-off for optional classification
TEST_SIZE = 0.2
CV_SPLITS, CV_REPEATS = 5, 3

for d in (FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)
