
"""Run the reproducible project pipeline from raw data to model outputs."""

import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

STEPS = [
    "scripts/prepare_data.py",
    "scripts/run_eda.py",
    "scripts/train_classification.py",
    "scripts/train_regression.py",
    "scripts/run_clustering.py",
]


def main():
    print("=" * 65)
    print("SPOTIFY MUSIC ANALYSIS - FULL PIPELINE")
    print("=" * 65)

    # Kiểm tra tất cả script trước khi chạy
    for step in STEPS:
        script_path = ROOT_DIR / step
        if not script_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy script: {script_path}"
            )

    # Chạy lần lượt từng bước từ thư mục gốc dự án
    for step in STEPS:
        print(f"\n===== Running {step} =====", flush=True)

        subprocess.run(
            [sys.executable, str(ROOT_DIR / step)],
            cwd=ROOT_DIR,
            check=True,
        )

        print(f"Completed: {step}", flush=True)

    print("\n" + "=" * 65)
    print("ALL PIPELINE STEPS COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
