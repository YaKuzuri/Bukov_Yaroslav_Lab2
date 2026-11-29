import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.utils.validation import validate_data, check_is_fitted




ID_COLS = ["listing_id"]
NONORDINAL_COLS = ["district", "house_type", "parking", "seller_type"]
ORDINAL_COLS = ["renovation", "furniture"]
CATEGORICAL_COLS = NONORDINAL_COLS + ORDINAL_COLS
AREA_COLS = ["total_area", "living_area", "kitchen_area"]
DISTANCE_COLS = ["metro_distance_m", "distance_to_center_km"]
CONTINUOUS_COLS = ["ceiling_height", "description_length", "rent_rub"] + AREA_COLS + DISTANCE_COLS
DISCRET_COLS = [
    "year_built", 
    "floors_total", 
    "floor", 
    "rooms", 
    "balcony",  
    "max_tenants",
    ]

NUMERIC_COLS = DISCRET_COLS + CONTINUOUS_COLS
BOOLEN_COLS = ["elevator", "appliances", "pets_allowed"]
DATE_COLS = ["publication_date"]


def del_response_time_hours(X: pd.DataFrame) -> pd.DataFrame:
    """Удаляет response_time_hours из датасета, как недоступный на момент предсказания признак"""
    
    return X.drop(columns=['response_time_hours']) 


# Функции для приведения типов
def to_numeric(X):
  # Переводим в DataFrame, приводим каждую колонку к числу (ошибки станут NaN)
  return pd.DataFrame(X).apply(pd.to_numeric, errors='coerce')


def clean_rooms(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy()
    df['is_studio'] = df['rooms'].str.contains('студия', na=False).astype(int)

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
    q1, q3 = series.quantile([0.25, 0.75])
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


class ConditionalColumnSwapper(BaseEstimator, TransformerMixin, OneToOneFeatureMixin):
    def __init__(self, col_pairs, condition="gt"):
        """
        col_pairs: список кортежей вида [('col1', 'col2'), ('col3', 'col4')]
        condition: условие замены ('gt' -> col1 > col2, 'lt' -> col1 < col2)
        """
        self.col_pairs = col_pairs
        self.condition = condition

    def fit(self, X, y=None):
        # Автоматически устанавливает self.n_features_in_ и self.feature_names_in_
        validate_data(self, X, dtype=None, reset=True, skip_check_array=True)
        return self

    def transform(self, X):
        check_is_fitted(self)
        # Проверяет соответствие числа и имён признаков тем, что были при fit
        validate_data(self, X, dtype=None, reset=False, skip_check_array=True)
        X_copy = X.copy()
        
        for col1, col2 in self.col_pairs:
            if self.condition == "gt":
                mask = X_copy[col1] > X_copy[col2]
            elif self.condition == "lt":
                mask = X_copy[col1] < X_copy[col2]
            else:
                raise ValueError("Условие должно быть 'gt' (больше) или 'lt' (меньше)")
                
            X_copy.loc[mask, [col1, col2]] = (
                X_copy.loc[mask, [col2, col1]].to_numpy()
            )
            
        return X_copy


def replace_invalid_floors(df):
    # Делаем копию, чтобы не словить SettingWithCopyWarning и не менять исходный датафрейм
    df = df.copy()
    df.loc[df["floors_total"] <= 0, "floors_total"] = np.nan
    return df


class ThresholdDivisorCleaner(BaseEstimator, TransformerMixin, OneToOneFeatureMixin):
    """
    Удаляет лишний порядоки в столбцах DataFrame, которые превышают заданный порог.
    """

    def __init__(self, columns, threshold=200, divisor=100):
        self.columns = columns
        self.threshold = threshold
        self.divisor = divisor

    def fit(self, X, y=None):
        # Автоматически устанавливает self.n_features_in_ и self.feature_names_in_
        validate_data(self, X, dtype=None, reset=True, skip_check_array=True)
        return self

    def transform(self, X):
        check_is_fitted(self)
        # Проверяет соответствие числа и имён признаков тем, что были при fit
        validate_data(self, X, dtype=None, reset=False, skip_check_array=True)
        X_copy = X.copy()
        # Если передали строку с одним названием, превращаем её в список для удобства
        cols = [self.columns] if isinstance(self.columns, str) else self.columns

        for col in cols:
            if col in X_copy.columns:
                mask = X_copy[col] > self.threshold
                X_copy.loc[mask, col] /= self.divisor
        return X_copy


class MultiHierarchicalMedianImputer(BaseEstimator, TransformerMixin):
    def __init__(
        self, 
        impute_map: dict[str, list[str] | tuple[list[str], int | None]], 
        default_rounding: int | None = None
    ):
        """
        impute_map: словарь вида:
            - {'col_name': (['by_col1', 'by_col2'], rounding)} — с индивидуальным округлением
            - {'col_name': ['by_col1', 'by_col2']} — с округлением default_rounding
        default_rounding: округление по умолчанию (None — без округления)
        """
        self.impute_map = impute_map
        self.default_rounding = default_rounding

    def _parse_config(self, config):
        """Разбирает значение из словаря на (by_cols, rounding)."""
        if isinstance(config, tuple):
            return config[0], config[1]
        return config, self.default_rounding

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_ = {}
        self.global_medians_ = {}

        for na_col, config in self.impute_map.items():
            by_cols, _ = self._parse_config(config)
            self.medians_[na_col] = []
            
            for i in range(len(by_cols), 0, -1):
                cols = by_cols[:i]
                agg = X.groupby(cols, dropna=False)[na_col].median()
                self.medians_[na_col].append((cols, agg))
            
            self.global_medians_[na_col] = X[na_col].median()
            
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        for na_col, config in self.impute_map.items():
            _, rounding = self._parse_config(config)

            # 1. Заполняем по иерархии групп
            for cols, agg in self.medians_[na_col]:
                if not X[na_col].isna().any():
                    break
                
                mapped = X[cols].merge(
                    agg.rename('_median'), 
                    on=cols, 
                    how='left'
                )['_median'].values
                
                X[na_col] = X[na_col].fillna(pd.Series(mapped, index=X.index))

            # 2. Закрываем остатки общей медианой из train
            X[na_col] = X[na_col].fillna(self.global_medians_[na_col])

            # 3. Индивидуальное округление
            if rounding is not None:
                X[na_col] = X[na_col].round(rounding)
                if rounding == 0:
                    # Используем стандартный int64 (без пропусков он безопасен для sklearn)
                    X[na_col] = X[na_col].astype('int64')

        return X

    def get_feature_names_out(self, input_features=None):
        return input_features





# 1. Кастомный трансформер для очистки текста и приведения категорий
class CategoricalCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.renovation_map = {
            'без ремонта': 'без ремонта',
            'нет ремонта': 'без ремонта',
            'требует ремонта': 'без ремонта',
            'косметический': 'косметический',
            'косм.': 'косметический',
            'косметический ремонт': 'косметический',
            'косметика': 'косметический',
            'евроремонт': 'евроремонт',
            'евро': 'евроремонт',
            'евро-ремонт': 'евроремонт',
            'дизайнерский': 'дизайнерский',
            'дизайнерский ремонт': 'дизайнерский',
            'дизайн': 'дизайнерский',
            'авторский': 'дизайнерский'
        }

    def fit(self, X, y=None):
        # Запоминаем имена столбцов при обучении
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        
        for col in X.columns:
            # Приводим к строке, убираем пробелы по краям и переводим в нижний регистр
            X[col] = X[col].astype(str).str.strip().str.lower()
            # Заменяем строковые 'nan' и 'none' на реальный np.nan
            X[col] = X[col].replace({'nan': np.nan, 'none': np.nan, '': np.nan})
            
        if 'renovation' in X.columns:
            X['renovation'] = X['renovation'].map(self.renovation_map)
            
        return X

    # Обязательно для корректной работы .set_output(transform="pandas")
    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return getattr(self, 'feature_names_in_', None)
    



