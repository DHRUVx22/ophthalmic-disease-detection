import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("RETINA_DATA", ROOT / "data" / "dataset"))
CACHE_DIR = ROOT / "data" / "cache"
MODEL_DIR = Path(os.environ.get("RETINA_MODELS", ROOT / "models"))
RESULTS_DIR = ROOT / "results"
SPLIT_FILE = ROOT / "results" / "split.csv"

CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
LABELS = {
    "cataract": "Cataract",
    "diabetic_retinopathy": "Diabetic retinopathy",
    "glaucoma": "Glaucoma",
    "normal": "Normal",
}
NORMAL = CLASSES.index("normal")

CACHE_SIZE = 256
INPUT_SIZE = 224
SEED = 42

# ImageNet statistics, because every backbone starts from ImageNet weights
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
