import argparse
import importlib
import pkgutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# Фиксируем единый random seed для воспроизводимости
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Корень проекта — папка, в которой лежит inference.py
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _register_custom_modules() -> None:
    """
    Импортирует пакет modules и все его подмодули, чтобы joblib.load()
    гарантированно нашёл кастомные трансформеры и функции препроцессинга.
    """
    modules_dir = PROJECT_ROOT / "modules"
    if not modules_dir.exists():
        return

    import modules  # noqa: F401

    for _, mod_name, _ in pkgutil.iter_modules([str(modules_dir)]):
        importlib.import_module(f"modules.{mod_name}")


_register_custom_modules()

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cliped_rent_price_model.joblib"
TARGET_COLUMN = "rent_rub"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Скрипт инференса модели предсказания арендной платы на тестовой выборке."
    )
    parser.add_argument(
        "--test_path",
        type=str,
        required=True,
        help="Путь к сырой тестовой выборке (.csv), например data/interim/test_data.csv",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Путь к сохранённому пайплайну модели (.joblib)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    test_path = Path(args.test_path).resolve()
    model_path = Path(args.model_path).resolve()

    if not test_path.exists():
        raise FileNotFoundError(f"Тестовый файл не найден: {test_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    # 1. Загрузка модели (единого pipeline: preprocessing + model) и сырой тестовой выборки
    model_pipeline = joblib.load(model_path)
    test_df = pd.read_csv(test_path, sep='\t', encoding='utf-8', dtype=str)

    if TARGET_COLUMN not in test_df.columns:
        raise ValueError(f"В тестовом датасете отсутствует целевая колонка '{TARGET_COLUMN}'")

    # Отделяем признаки и целевую переменную (оцениваем на всём тесте без удаления строк)
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = pd.to_numeric(test_df[TARGET_COLUMN], errors="coerce")

    # 2. Получение прогнозов через predict
    predictions = model_pipeline.predict(X_test)

    # 3. Расчёт обязательных метрик на всём тесте
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)

    # 4. Сохранение предсказаний в ту же папку, где находилась тестовая выборка
    output_dir = test_path.parent
    test_filename = test_path.stem  # название тестового файла без .csv

    predicts_path = output_dir / f"{test_filename}_predicts.csv"
    result_df = test_df.copy()
    result_df["predict"] = predictions
    result_df.to_csv(predicts_path, index=False)

    # 5. Сохранение значений метрик строго в заданном формате
    metrics_path = output_dir / f"{test_filename}_metrics.txt"
    metrics_line = f"R2={r2:.4f}|MAE={mae:.2f}|RMSE={rmse:.2f}"
    metrics_path.write_text(metrics_line + "\n", encoding="utf-8")

    print(f"Инференс завершён успешно.")
    print(f"Метрики: {metrics_line}")
    print(f"Предсказания сохранены в: {predicts_path}")
    print(f"Метрики сохранены в: {metrics_path}")


if __name__ == "__main__":
    main()
