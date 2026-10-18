from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "METABRIC_RNA_Mutation.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

RANDOM_STATE = 42
HORIZON_MONTHS = 60   # horizonte de predicción: 5 años