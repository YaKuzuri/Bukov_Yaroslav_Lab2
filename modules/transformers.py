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
    


class RawFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Выполняется В САМОМ НАЧАЛЕ (до dropper и исправления аномалий).
    Извлекает дату, скорость ответа и фиксирует факт наличия «грязных» данных до их чистки.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Временные признаки из publication_date
        if "publication_date" in df.columns:
            dt = pd.to_datetime(df["publication_date"], errors="coerce")
            df["pub_month"] = dt.dt.month.fillna(-1).astype(int)
            df["pub_dayofweek"] = dt.dt.dayofweek.fillna(-1).astype(int)

        # 3. Флаг аномалий в сырых данных (до того, как swap и cleaners их исправят)
        tot = pd.to_numeric(df.get("total_area"), errors="coerce")
        liv = pd.to_numeric(df.get("living_area"), errors="coerce")
        kit = pd.to_numeric(df.get("kitchen_area"), errors="coerce")
        flr = pd.to_numeric(df.get("floor"), errors="coerce")
        flr_tot = pd.to_numeric(df.get("floors_total"), errors="coerce")
        yr = pd.to_numeric(df.get("year_built"), errors="coerce")

        anomaly_liv_plus_kit = (liv + kit) > tot
        anomaly_flr_more_flr_tot = flr > flr_tot
        anomaly_yr_more_2026 = yr > 2026
        anomaly_tot_less_0 = tot <= 0

        df["anomaly_liv_plus_kit"] = anomaly_liv_plus_kit.fillna(False).astype(int)
        df["anomaly_flr_more_flr_tot"] = anomaly_flr_more_flr_tot.fillna(False).astype(int)
        df["anomaly_yr_more_2026"] = anomaly_yr_more_2026.fillna(False).astype(int)
        df["anomaly_tot_less_0"] = anomaly_tot_less_0.fillna(False).astype(int)

        anomaly_mask = (
            (anomaly_liv_plus_kit)
            | (anomaly_flr_more_flr_tot)
            | (anomaly_yr_more_2026)
            | (anomaly_tot_less_0)
        )
        df["has_data_anomaly"] = anomaly_mask.fillna(False).astype(int)

        return df

    def set_output(self, *, transform=None):
        return self


class DomainFeatureGenerator(BaseEstimator, TransformerMixin):
    """
    Выполняется ПОСЛЕ всех импутаций (данные чистые и без NaN), но ДО кодирования.
    Считает отношения, comfort_score и групповые статистики строго по train-фолду.
    """
    def __init__(self, current_year=2026):
        self.current_year = current_year

    def fit(self, X, y=None):
        df = X.copy()
        # Запоминаем агрегаты на train во избежание утечки данных (Data Leakage)
        self.district_rooms_area_mean_ = (
            df.groupby(["district", "rooms"])["total_area"].mean().to_dict()
        )
        self.district_area_mean_ = df.groupby("district")["total_area"].mean().to_dict()
        self.global_area_mean_ = df["total_area"].mean()

        self.district_metro_median_ = (
            df.groupby("district")["metro_distance_m"].median().to_dict()
        )
        self.global_metro_median_ = df["metro_distance_m"].median()

        self.house_type_area_mean_ = (
            df.groupby("house_type")["total_area"].mean().to_dict()
        )
        return self

    def transform(self, X):
        df = X.copy()
        eps = 1e-5

        # --- 1. Пространство и планировка ---
        safe_total_area = df["total_area"].clip(lower=1.0)
        df["living_ratio"] = df["living_area"] / safe_total_area
        df["kitchen_ratio"] = df["kitchen_area"] / safe_total_area
        df["non_living_area"] = df["total_area"] - df["living_area"] - df["kitchen_area"]

        # Учёт студий (rooms == 0): делим на 1, чтобы избежать inf
        effective_rooms = np.where(df["rooms"] == 0, 1, df["rooms"]).clip(min=1)
        df["avg_room_area"] = np.where(
            df["rooms"] == 0,
            df["total_area"],
            df["living_area"] / effective_rooms,
        )

        df["volume_m3"] = df["total_area"] * df["ceiling_height"]
        df["area_per_tenant"] = df["total_area"] / df["max_tenants"].clip(lower=1.0)

        # --- 2. Этажность и дом ---
        safe_floors_total = df["floors_total"].clip(lower=1.0)
        df["is_first_floor"] = (df["floor"] == 1).astype(int)
        df["is_last_floor"] = (df["floor"] == df["floors_total"]).astype(int)
        df["floor_ratio"] = df["floor"] / safe_floors_total

        # elevator на этом этапе уже очищен CategoricalCleaner ("no" / "yes")
        is_no_elevator = df["elevator"].astype(str).str.lower().isin(["no", "0", "false"])
        df["walk_up_high"] = (is_no_elevator & (df["floor"] >= 4)).astype(int)

        df["building_age"] = (self.current_year - df["year_built"]).clip(lower=0)

        # Категориальная эпоха застройки
        bins = [-np.inf, 1917, 1957, 1985, 2005, 2015, np.inf]
        labels = ["pre_1917", "stalinka", "soviet_panel", "early_modern", "modern_2005_2015", "new_2015_plus"]
        df["building_era"] = pd.cut(df["year_built"], bins=bins, labels=labels).astype(str)

        # --- 3. Локация и транспорт ---
        df["is_walking_metro"] = (df["metro_distance_m"] <= 1000).astype(int)
        df["center_to_metro_ratio"] = (df["distance_to_center_km"] * 1000.0) / (
            df["metro_distance_m"].clip(lower=0) + 1.0
        )

        # --- 4. Comfort Score ---
        has_furn = df["furniture"].astype(str).str.lower().isin(["частично", "полностью", "yes", "1"]).astype(int)
        has_appl = df["appliances"].astype(str).str.lower().isin(["yes", "1", "true"]).astype(int)
        has_balc = (df["balcony"] > 0).astype(int)
        has_elev = (~is_no_elevator).astype(int)
        has_park = df["parking"].astype(str).str.lower().isin(["открытая", "подземная", "yes", "1"]).astype(int)
        df["comfort_score"] = has_furn + has_appl + has_balc + has_elev + has_park

        # --- 5. Контекстные агрегаты (без утечки) ---
        # Средняя площадь по (district, rooms) с fallback на district -> global
        dr_keys = list(zip(df["district"], df["rooms"]))
        mapped_dr_area = pd.Series(dr_keys, index=df.index).map(self.district_rooms_area_mean_)
        mapped_d_area = df["district"].map(self.district_area_mean_).fillna(self.global_area_mean_)
        ref_district_area = mapped_dr_area.fillna(mapped_d_area)
        df["area_diff_district"] = df["total_area"] - ref_district_area

        # Медиана метро по району
        ref_metro = df["district"].map(self.district_metro_median_).fillna(self.global_metro_median_)
        df["district_metro_diff"] = df["metro_distance_m"] - ref_metro

        # Отношение площади к средней по типу дома
        ref_ht_area = df["house_type"].map(self.house_type_area_mean_).fillna(self.global_area_mean_)
        df["house_type_area_ratio"] = df["total_area"] / (ref_ht_area + eps)

        return df

    def set_output(self, *, transform=None):
        return self

def clip_non_negative(x):
    return np.clip(x, 0, None)
