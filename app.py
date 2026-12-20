from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(source):
    try:
        frame = pd.read_csv(source)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError("Не удалось прочитать CSV в UTF-8.") from error
    if "prediction" not in frame.columns:
        raise ValueError("В CSV нужен столбец prediction.")
    if frame.empty:
        raise ValueError("В CSV нет строк.")
    values = pd.to_numeric(frame["prediction"], errors="coerce")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("Столбец prediction должен содержать конечные числа.")
    return values.astype(float)


def main():
    st.set_page_config(page_title="Предсказания", layout="wide")
    alt.data_transformers.disable_max_rows()
    st.title("Предсказания")
    demo = st.checkbox("Пример: июнь и сентябрь 2026", value=True,
                       help="Снимите флажок для загрузки своих CSV.")
    labels = ["Базовая", "Новая"]
    uploads = {
        name: column.file_uploader(name, type="csv", disabled=demo,
                                   help="CSV со столбцом prediction.")
        for name, column in zip(labels, st.columns(2))
    }
    if demo:
        folder = Path(__file__).parent / "examples"
        sources = dict(zip(labels, [folder / "predictions_baseline.csv", folder / "predictions_new.csv"]))
    else:
        if any(source is None for source in uploads.values()):
            st.info("Загрузите два CSV со столбцом prediction.")
            return
        sources = uploads
    datasets = {}
    for name, source in sources.items():
        try:
            datasets[name] = read_predictions(source)
        except (ValueError, OSError) as error:
            st.error(f"{name}: {error}")
            return

    summary = pd.DataFrame({name: values.describe(percentiles=[.05, .5, .95])
                            for name, values in datasets.items()}).T.rename(columns={
        "count": "Объекты", "mean": "Среднее", "std": "Стд. откл.", "min": "Мин.",
        "5%": "P05", "50%": "Медиана", "95%": "P95", "max": "Макс.",
    })
    summary["Объекты"] = summary["Объекты"].astype(int)
    st.dataframe(summary.round(2).rename_axis("Выборка"), width="stretch")

    combined = pd.concat([values.to_frame("prediction").assign(sample=name)
                          for name, values in datasets.items()], ignore_index=True)
    color = alt.Color("sample:N", title="Выборка", scale=alt.Scale(
        domain=labels, range=["#0072B2", "#D55E00"],
    ))
    histogram = alt.Chart(combined).transform_joinaggregate(
        total="count()", groupby=["sample"],
    ).transform_calculate(weight="1 / datum.total").mark_bar(opacity=.5).encode(
        x=alt.X("prediction:Q", bin=alt.Bin(maxbins=40), title="Предсказание"),
        y=alt.Y("sum(weight):Q", stack=None, title="Доля объектов", axis=alt.Axis(format="%")),
        color=color,
        tooltip=[alt.Tooltip("sample:N", title="Выборка"),
                 alt.Tooltip("sum(weight):Q", title="Доля", format=".1%")],
    ).properties(title="Распределение", height=300)

    cumulative = []
    for name, values in datasets.items():
        ordered = np.sort(values.to_numpy())
        cumulative.append(pd.DataFrame({
            "prediction": np.r_[ordered[0], ordered],
            "fraction": np.arange(len(ordered) + 1) / len(ordered), "sample": name,
        }))
    cdf = alt.Chart(pd.concat(cumulative, ignore_index=True)).mark_line(
        interpolate="step-after",
    ).encode(
        x=alt.X("prediction:Q", title="Предсказание"),
        y=alt.Y("fraction:Q", title="Доля объектов", axis=alt.Axis(format="%")),
        color=color,
        tooltip=[alt.Tooltip("sample:N", title="Выборка"),
                 alt.Tooltip("prediction:Q", title="Предсказание", format=".2f"),
                 alt.Tooltip("fraction:Q", title="Доля", format=".1%")],
    ).properties(title="Накопленная доля", height=300)
    left, right = st.columns(2)
    left.altair_chart(histogram, width="stretch")
    right.altair_chart(cdf, width="stretch")


if __name__ == "__main__":
    main()
