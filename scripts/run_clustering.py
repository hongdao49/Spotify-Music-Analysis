import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_clean_data
from src.models.clustering import run_clustering
if __name__ == "__main__":
    scores, profile, best_k = run_clustering(load_clean_data())
    print(scores); print(profile); print(f"Selected k by silhouette: {best_k}")
