import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import style as ss

def iqr_outliers(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


def continious_cols_info(df: pd.DataFrame, continious_cols: list) -> pd.DataFrame:
    dist = pd.DataFrame({
        "skew": df[continious_cols].dropna().apply(stats.skew),
        "kurtosis": df[continious_cols].dropna().apply(stats.kurtosis),
        "Shapiro p-value": df[continious_cols].dropna().apply(lambda s: stats.shapiro(s).pvalue),
        "выбросов по IQR": df[continious_cols].dropna().apply(lambda s: iqr_outliers(s).sum()),
    })
    dist["нормальное (α=0.05)"] = dist["Shapiro p-value"] > 0.05
    dist["Shapiro p-value"] = dist["Shapiro p-value"].map("{:.1e}".format)
    dist = dist.round(3)
    return dist


def calc_cols_and_rows_count(df_cols_list: list, cols_default_count: int = 4) -> tuple:
    cell_count = len(df_cols_list) 
    rows_count = cell_count // cols_default_count + (cell_count % cols_default_count > 0)
    return rows_count, cols_default_count


def continious_cols_plots(df: pd.DataFrame, continious_cols: list) -> None:
    rows_count, cols_count = calc_cols_and_rows_count(continious_cols)
    fig, axes = plt.subplots(rows_count, cols_count, figsize=(16, 6))
    for ax, col in zip(axes.ravel(), continious_cols):
        sns.histplot(
            df[col], bins=30, kde=True, 
            ax=ax, color=ss.GREEN, edgecolor=ss.WHITE
        )
        ax.set_title(f"{col}  (skew={stats.skew(df[col].dropna()):.2f})")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Распределения непрерывных признаков", fontweight="bold")
    plt.tight_layout()
    plt.show()


def violin_plots(df: pd.DataFrame, continious_cols: list[str]) -> None:
    """
    Функция для отрисовки виолинных диаграмм для выбранных колонок
    """

    rows_count, cols_count = calc_cols_and_rows_count(continious_cols)

    # Добавляем subplot_titles, чтобы над каждым графиком было название колонки
    fig = make_subplots(rows=rows_count, cols=cols_count, subplot_titles=continious_cols)

    for i, col in enumerate(continious_cols):
        row = i // cols_count + 1
        col_idx = i % cols_count + 1
        
        fig.add_trace(
            go.Violin(
                y=df[col], 
                name=col,
                box_visible=True,      # Показывает мини-боксплот внутри (по желанию)
                meanline_visible=True  # Показывает линию среднего
            ),
            row=row,
            col=col_idx
        )

    # Динамически увеличиваем высоту графика в зависимости от количества строк
    fig.update_layout(
        title_text="Violin / Density Plots (Independent Scales)",
        showlegend=False,
        height=300 * rows_count
    )
    fig.show()


def violin_plots_by_target(
    df: pd.DataFrame, target_col: str, category_cols: list[str]
) -> None:
    """
    Отрисовка виолинных диаграмм для целевой переменной в разбивке по признакам.
    """
    
    for col in category_cols:

        fig = px.violin(
            df,
            x=col,
            y=target_col,
            color=col, 
            box=True,  # Мини-боксплот внутри
            points="outliers",  # Показывать выбросы (или False, если не нужны)
            title=f"Распределение {target_col} по категориям {col}",
        )

        fig.update_layout()
        fig.show()


def qq_plots(df: pd.DataFrame, cols: list) -> pd.DataFrame: 

    LOG_TRANSFORMS = {col: ("ln", np.log) for col in cols}
    SKEWED = list(LOG_TRANSFORMS.keys())

    fig, axes = plt.subplots(2, 8, figsize=(20, 14))
    for j, col in enumerate(SKEWED):
        fname, func = LOG_TRANSFORMS[col]
        for i, (vals, label) in enumerate(
            [(df[col].dropna(), col), (func(df[col].dropna()), f"{fname}({col})")]
        ):
            # make ordered statistics medians and ordered statistics of the residuals 
            (osm, osr), (slope, intercept, _) = stats.probplot(vals, dist="norm")
            ax = axes[i, j]
            ax.scatter(osm, osr, s=10, color=ss.BLUE if i == 0 else ss.GREEN, alpha=0.6)
            ax.plot(osm, slope * osm + intercept, color=ss.GRAY, lw=1.5)
            ax.set_title(f"Q-Q: {label}")
            ax.set_xlabel("теоретические квантили N(0,1)")
            ax.set_ylabel("выборочные квантили")
    plt.tight_layout()
    plt.show()

    compare = pd.DataFrame({
        "преобразование": [LOG_TRANSFORMS[c][0] for c in SKEWED],
        "IQR-выбросов (исх.)": [iqr_outliers(df[c]).sum() for c in SKEWED],
        "IQR-выбросов (log)": [iqr_outliers(LOG_TRANSFORMS[c][1](df[c])).sum() for c in SKEWED],
        "skew (исх.)": [stats.skew(df[c].dropna()) for c in SKEWED],
        "skew (log)": [stats.skew(LOG_TRANSFORMS[c][1](df[c].dropna())) for c in SKEWED],
    }, index=SKEWED)

    return compare.round(2)


def plot_corr_heatmap(df: pd.DataFrame, corr_cols: list['str'], method: str = "spearman") -> None:

    corr = df[corr_cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr, mask=mask, cmap=ss.DIVERGING_CMAP, vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.5,
        cbar_kws={"shrink": 0.7, "label": "Spearman ρ"}, ax=ax
    )
    ax.set_title("Тепловая карта корреляция")
    ax.grid(False)
    plt.tight_layout()
    plt.show()