
import pandas as pd

from src.config import RAW_DATA_PATH, CLEAN_DATA_PATH
from src.data.cleaning import clean_data, build_data_dictionary


def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """
    Đọc dữ liệu Spotify gốc.
    Không chỉnh sửa hoặc ghi đè dữ liệu nguồn.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu gốc: {path}"
        )

    return pd.read_csv(path)


def save_clean_data(
    df: pd.DataFrame,
    path=CLEAN_DATA_PATH
) -> None:
    """
    Lưu dữ liệu sau khi làm sạch.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def save_data_dictionary(
    df: pd.DataFrame,
    path=None
) -> None:
    """
    Tạo và lưu Data Dictionary.

    Mặc định lưu cùng thư mục với CLEAN_DATA_PATH.
    """

    if path is None:
        path = CLEAN_DATA_PATH.parent / "data_dictionary.csv"

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dictionary = build_data_dictionary(df)

    dictionary.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def load_clean_data(
    path=CLEAN_DATA_PATH,
    force_refresh=False,
    save=True
) -> pd.DataFrame:
    """
    Nạp dữ liệu sạch.

    force_refresh=False:
        Đọc file sạch đã tồn tại nếu có.

    force_refresh=True:
        Đọc lại dữ liệu gốc và chạy toàn bộ cleaning pipeline.

    save=True:
        Lưu dữ liệu sạch và Data Dictionary.
    """

    if path.exists() and not force_refresh:
        return pd.read_csv(path)

    raw_data = load_raw_data()

    clean_df = clean_data(raw_data)

    if save:
        save_clean_data(clean_df, path)
        save_data_dictionary(clean_df)

    return clean_df
