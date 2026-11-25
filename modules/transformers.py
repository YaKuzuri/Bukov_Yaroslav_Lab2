import pandas as pd
import numpy as np


CATEGORICAL_COLS = ["listing_id", "district", "house_type", "parking", "seller_type"]
ORDINAL_COLS = ["renovation", "furniture"]
AREA_COL = ["total_area", "living_area", "kitchen_area"]
DISTANCE_COL = ["metro_distance_m", "distance_to_center_km"]
NUMERIC_COLS = [
    "year_built", 
    "floors_total", 
    "floor", 
    "rooms", 
    "ceiling_height", 
    "balcony", 
    "description_length", 
    "response_time_hours", 
    "max_tenants",
    "rent_rub"
    ] + AREA_COL + DISTANCE_COL
BOOLEN_COLS = ["elevator", "appliances", "pets_allowed"]
DATE_COLS = ["publication_date"]


def make_dtypes_map() -> dict:
    """Возвращает словарь с типами данных для каждого столбца в датасете. """
    dtypes_map = {}

    # Добавляем типы для категориальных колонок
    for col in CATEGORICAL_COLS:
        dtypes_map[col] = str

    # Добавляем типы для порядковых колонок
    for col in ORDINAL_COLS:
        dtypes_map[col] = str

    # Добавляем типы для числовых колонок
    for col in NUMERIC_COLS:
        dtypes_map[col] = float

    return dtypes_map


def clean_rooms(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    df['rooms'] = (
        df['rooms']
        .str.lower()
        .replace({'студия': '0'})
        .str.extract(r'(\d+)', expand=False)
        .astype(int)
    )
    return df 


def col_to_datetime(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    df['publication_date'] = pd.to_datetime(df['publication_date'], format='%m/%d/%Y', errors='coerce')
  
    return df 


def iqr_clean(
    df: pd.DataFrame,
    col: str,
    mode: str = "filter",
    k: float = 1.5,
    use_log: bool = False,
    keep_na: bool = True,
) -> pd.DataFrame | None:
    """
    Очистка выбросов по методу IQR.
    mode:
      - 'filter' : возвращает DataFrame без строк с выбросами
      - 'clip'   : возвращает копию DataFrame с обрезанными по границам значениями
      - 'info'   : выводит границы и количество выбросов, возвращает None
    """
    series = np.log1p(df[col]) if use_log else df[col]
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - k * iqr
    upper = q3 + k * iqr

    if use_log:
        lower = np.expm1(lower)
        upper = np.expm1(upper)

    is_in_bounds = df[col].between(lower, upper)
    if keep_na:
        is_in_bounds = is_in_bounds | df[col].isna()

    if mode == "info":
        total = len(df)
        outliers_count = (~is_in_bounds).sum()
        lower_outliers = (df[col] < lower).sum()
        upper_outliers = (df[col] > upper).sum()

        print(f"[{col}] Границы: [{lower:.4f}, {upper:.4f}]")
        print(
            f"[{col}] Выбросов: {outliers_count} ({outliers_count / total:.2%}) | "
            f"Снизу: {lower_outliers} ({lower_outliers / total:.2%}), "
            f"Сверху: {upper_outliers} ({upper_outliers / total:.2%})"
        )
        return None

    if mode == "filter":
        return df[is_in_bounds].copy()

    if mode == "clip":
        df_out = df.copy()
        df_out[col] = df_out[col].clip(lower=lower, upper=upper)
        return df_out

    raise ValueError(f"Неизвестный режим mode='{mode}'. Используйте 'filter', 'clip' или 'info'.")

