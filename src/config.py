"""Central configuration: paths and hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = MODELS_DIR / "ser_model.keras"
NORM_PATH = MODELS_DIR / "norm.npz"
CLASSES_PATH = MODELS_DIR / "classes.json"

# Audio / features
SR = 22050          # sample rate
DURATION = 3.0      # seconds; clips are padded / trimmed to this length
N_MFCC = 40
HOP_LENGTH = 512

# Training
SEED = 42
BATCH_SIZE = 32
EPOCHS = 80
