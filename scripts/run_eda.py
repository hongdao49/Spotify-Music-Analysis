import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_clean_data
from src.eda.analysis import save_eda_outputs
if __name__ == "__main__":
    df = load_clean_data(); summary = save_eda_outputs(df)
    print(summary)
    print("EDA charts saved in reports/figures")
