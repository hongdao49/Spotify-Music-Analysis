import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_raw_data
from src.data.cleaning import clean_data, build_data_dictionary
from src.config import CLEAN_DATA_PATH, METRICS_DIR

if __name__ == "__main__":
    raw = load_raw_data(); clean = clean_data(raw)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True); METRICS_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_DATA_PATH, index=False, encoding="utf-8-sig")
    build_data_dictionary(clean).to_csv(METRICS_DIR / "data_dictionary.csv", index=False, encoding="utf-8-sig")
    print(f"Raw shape: {raw.shape}; Clean shape: {clean.shape}")
    print(f"Missing values after cleaning: {int(clean.isna().sum().sum())}")
    print(f"Unique track_id: {clean.track_id.nunique():,}; records: {len(clean):,}")
