from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


DATA_CANDIDATES = (
    "sales_data.csv",
    "Superstore.csv",
    "Sample - Superstore.csv",
    "data/sales_data.csv",
    "data/Superstore.csv",
    "data/Sample - Superstore.csv",
)


@dataclass(frozen=True)
class ForecastResult:
    history: pd.DataFrame
    forecast: pd.DataFrame
    mae: float
    rmse: float
    model_name: str


st.set_page_config(
    page_title="Sales Analytics App",
    page_icon="SA",
    layout="wide",
    initial_sidebar_state="expanded",
)


def standardize_columns(data: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    normalized = {column.strip().lower().replace("_", " "): column for column in data.columns}

    aliases = {
        "order_date": ("order date", "date", "order_date", "ship date"),
        "sales": ("sales", "sale", "revenue", "amount"),
        "region": ("region", "market", "state region"),
        "category": ("category", "product category"),
        "sub_category": ("sub-category", "sub category", "subcategory", "product sub-category"),
    }

    for target, names in aliases.items():
        for name in names:
            if name in normalized:
                rename_map[normalized[name]] = target
                break

    data = data.rename(columns=rename_map).copy()
    required_columns = {"order_date", "sales", "region", "category", "sub_category"}
    missing = sorted(required_columns.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data["order_date"] = pd.to_datetime(data["order_date"], errors="coerce")
    data["sales"] = pd.to_numeric(data["sales"], errors="coerce")
    data = data.dropna(subset=["order_date", "sales", "region", "category", "sub_category"])
    data["year"] = data["order_date"].dt.year
    data["month"] = data["order_date"].dt.to_period("M").dt.to_timestamp()
    return data


def create_sample_sales_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    regions = ["Central", "East", "South", "West"]
    categories = {
        "Furniture": ["Bookcases", "Chairs", "Furnishings", "Tables"],
        "Office Supplies": ["Appliances", "Binders", "Paper", "Storage"],
        "Technology": ["Accessories", "Copiers", "Machines", "Phones"],
    }

    rows = []
    for date in dates:
        seasonal = 1 + 0.22 * np.sin((date.month - 1) / 12 * 2 * np.pi)
        trend = 1 + ((date.year - 2021) * 0.08)
        orders = rng.integers(10, 22)
        for _ in range(orders):
            category = rng.choice(list(categories))
            sub_category = rng.choice(categories[category])
            region = rng.choice(regions, p=[0.22, 0.31, 0.19, 0.28])
            category_multiplier = {"Furniture": 1.25, "Office Supplies": 0.72, "Technology": 1.55}[category]
            region_multiplier = {"Central": 0.94, "East": 1.12, "South": 0.87, "West": 1.08}[region]
            sales = rng.gamma(4.2, 58) * seasonal * trend * category_multiplier * region_multiplier
            rows.append(
                {
                    "order_date": date,
                    "sales": round(float(sales), 2),
                    "region": region,
                    "category": category,
                    "sub_category": sub_category,
                }
            )

    data = pd.DataFrame(rows)
    anomaly_months = pd.to_datetime(["2022-11-01", "2023-03-01", "2024-10-01"])
    for anomaly_month in anomaly_months:
        mask = data["order_date"].dt.to_period("M").dt.to_timestamp() == anomaly_month
        data.loc[mask, "sales"] *= 1.85
    return standardize_columns(data)


@st.cache_data(show_spinner=False)
def load_sales_data() -> tuple[pd.DataFrame, str]:
    for candidate in DATA_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return standardize_columns(pd.read_csv(path, encoding_errors="ignore")), str(path)
    return create_sample_sales_data(), "generated sample data"


@st.cache_data(show_spinner=False)
def load_uploaded_sales_data(uploaded_file_name: str, uploaded_file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    return standardize_columns(pd.read_csv(BytesIO(uploaded_file_bytes), encoding_errors="ignore"))


def monthly_sales(data: pd.DataFrame, group_column: str | None = None) -> pd.DataFrame:
    grouping = ["month"] + ([group_column] if group_column else [])
    return data.groupby(grouping, as_index=False)["sales"].sum().sort_values("month")


def metric_row(data: pd.DataFrame) -> None:
    total_sales = data["sales"].sum()
    total_orders = len(data)
    avg_order = data["sales"].mean()
    active_months = data["month"].nunique()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total sales", f"${total_sales:,.0f}")
    col2.metric("Orders", f"{total_orders:,}")
    col3.metric("Avg. order value", f"${avg_order:,.0f}")
    col4.metric("Active months", f"{active_months:,}")


def make_forecast(data: pd.DataFrame, dimension: str, value: str, horizon: int) -> ForecastResult:
    filtered = data[data[dimension] == value]
    series = monthly_sales(filtered).set_index("month")["sales"].asfreq("MS").fillna(0.0)

    if len(series) < 8:
        baseline = float(series.tail(3).mean()) if len(series) else 0.0
        future_dates = pd.date_range(series.index.max() + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        forecast = pd.Series([baseline] * horizon, index=future_dates)
        history = series.reset_index(name="sales")
        forecast_frame = forecast.reset_index()
        forecast_frame.columns = ["month", "forecast_sales"]
        return ForecastResult(history, forecast_frame, 0.0, 0.0, "3-month average")

    train = series.iloc[:-3]
    test = series.iloc[-3:]

    seasonal_prediction = train.groupby(train.index.month).mean().reindex(test.index.month).to_numpy()
    moving_average_prediction = np.repeat(train.tail(3).mean(), len(test))

    x_train = np.arange(len(train), dtype=float)
    coefficient = np.polyfit(x_train, train.to_numpy(), 1)
    trend_prediction = np.polyval(coefficient, np.arange(len(train), len(train) + len(test)))

    candidates = {
        "seasonal monthly average": seasonal_prediction,
        "3-month moving average": moving_average_prediction,
        "linear trend": trend_prediction,
    }

    scores = {}
    for model_name, prediction in candidates.items():
        errors = test.to_numpy() - np.maximum(prediction, 0)
        scores[model_name] = {
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors**2))),
        }

    best_model = min(scores, key=lambda name: scores[name]["rmse"])
    future_dates = pd.date_range(series.index.max() + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    if best_model == "seasonal monthly average":
        monthly_profile = series.groupby(series.index.month).mean()
        forecast_values = monthly_profile.reindex(future_dates.month).to_numpy()
    elif best_model == "linear trend":
        forecast_values = np.polyval(coefficient, np.arange(len(series), len(series) + horizon))
    else:
        forecast_values = np.repeat(series.tail(3).mean(), horizon)

    forecast = pd.DataFrame(
        {
            "month": future_dates,
            "forecast_sales": np.maximum(forecast_values, 0),
        }
    )

    return ForecastResult(
        history=series.reset_index(name="sales"),
        forecast=forecast,
        mae=scores[best_model]["mae"],
        rmse=scores[best_model]["rmse"],
        model_name=best_model,
    )


def detect_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    monthly = monthly_sales(data)
    monthly["rolling_median"] = monthly["sales"].rolling(window=6, center=True, min_periods=3).median()
    residual = monthly["sales"] - monthly["rolling_median"]
    mad = np.median(np.abs(residual.dropna() - np.median(residual.dropna())))
    threshold = 3.5 * mad if mad > 0 else residual.std() * 2
    monthly["is_anomaly"] = residual.abs() > threshold
    return monthly


def cluster_sub_categories(data: pd.DataFrame) -> pd.DataFrame:
    monthly = data.groupby(["sub_category", "month"], as_index=False)["sales"].sum()
    summary = monthly.groupby("sub_category").agg(
        total_sales=("sales", "sum"),
        avg_monthly_sales=("sales", "mean"),
        sales_volatility=("sales", "std"),
        active_months=("month", "nunique"),
    )
    summary["sales_volatility"] = summary["sales_volatility"].fillna(0)

    total_rank = summary["total_sales"].rank(pct=True)
    avg_rank = summary["avg_monthly_sales"].rank(pct=True)
    score = (total_rank * 0.65) + (avg_rank * 0.35)
    summary["demand_cluster"] = pd.cut(
        score,
        bins=[0, 0.34, 0.67, 1.0],
        labels=["Low Demand", "Medium Demand", "High Demand"],
        include_lowest=True,
    )
    return summary.reset_index().sort_values(["demand_cluster", "total_sales"], ascending=[False, False])


def sales_overview_page(data: pd.DataFrame) -> None:
    st.title("Sales Overview Dashboard")
    metric_row(data)

    yearly = data.groupby("year", as_index=False)["sales"].sum()
    monthly = monthly_sales(data)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(yearly, x="year", y="sales", text_auto=".2s", title="Total Sales by Year"),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            px.line(monthly, x="month", y="sales", markers=True, title="Monthly Sales Trend"),
            use_container_width=True,
        )

    st.subheader("Sales by Region and Category")
    region_options = sorted(data["region"].unique())
    category_options = sorted(data["category"].unique())
    selected_regions = st.multiselect("Region", region_options, default=region_options)
    selected_categories = st.multiselect("Category", category_options, default=category_options)

    filtered = data[data["region"].isin(selected_regions) & data["category"].isin(selected_categories)]
    grouped = filtered.groupby(["region", "category"], as_index=False)["sales"].sum()
    st.plotly_chart(
        px.bar(
            grouped,
            x="region",
            y="sales",
            color="category",
            barmode="group",
            title="Filtered Sales by Region and Category",
        ),
        use_container_width=True,
    )


def forecast_page(data: pd.DataFrame) -> None:
    st.title("Forecast Explorer")
    col1, col2, col3 = st.columns([1.1, 1.4, 1])
    dimension_label = col1.selectbox("Forecast by", ["Category", "Region"])
    dimension = dimension_label.lower()
    value = col2.selectbox(f"Select {dimension_label}", sorted(data[dimension].unique()))
    horizon = col3.slider("Forecast horizon", min_value=1, max_value=3, value=3, step=1)

    result = make_forecast(data, dimension, value, horizon)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result.history["month"], y=result.history["sales"], name="Actual sales", mode="lines+markers"))
    fig.add_trace(
        go.Scatter(
            x=result.forecast["month"],
            y=result.forecast["forecast_sales"],
            name="Forecast sales",
            mode="lines+markers",
            line={"dash": "dash"},
        )
    )
    fig.update_layout(title=f"{value} Sales Forecast ({result.model_name})", xaxis_title="Month", yaxis_title="Sales")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Best model", result.model_name.title())
    col2.metric("MAE", f"${result.mae:,.0f}")
    col3.metric("RMSE", f"${result.rmse:,.0f}")
    st.dataframe(result.forecast.assign(month=result.forecast["month"].dt.strftime("%Y-%m")), use_container_width=True)


def anomaly_page(data: pd.DataFrame) -> None:
    st.title("Anomaly Report")
    anomalies = detect_anomalies(data)
    fig = px.line(anomalies, x="month", y="sales", markers=True, title="Monthly Sales Anomaly Detection")
    anomaly_points = anomalies[anomalies["is_anomaly"]]
    fig.add_trace(
        go.Scatter(
            x=anomaly_points["month"],
            y=anomaly_points["sales"],
            mode="markers",
            marker={"color": "#D62728", "size": 12, "symbol": "x"},
            name="Detected anomaly",
        )
    )
    st.plotly_chart(fig, use_container_width=True)

    table = anomaly_points[["month", "sales"]].copy()
    table["month"] = table["month"].dt.strftime("%Y-%m")
    table["sales"] = table["sales"].round(2)
    st.dataframe(table.rename(columns={"month": "Anomaly date", "sales": "Sales"}), use_container_width=True)


def demand_segments_page(data: pd.DataFrame) -> None:
    st.title("Product Demand Segments")
    clusters = cluster_sub_categories(data)
    fig = px.scatter(
        clusters,
        x="avg_monthly_sales",
        y="sales_volatility",
        size="total_sales",
        color="demand_cluster",
        hover_name="sub_category",
        title="Sub-Category Demand Clusters",
        labels={
            "avg_monthly_sales": "Average monthly sales",
            "sales_volatility": "Sales volatility",
            "demand_cluster": "Demand cluster",
        },
    )
    st.plotly_chart(fig, use_container_width=True)

    table = clusters[["sub_category", "demand_cluster", "total_sales", "avg_monthly_sales", "active_months"]].copy()
    table["total_sales"] = table["total_sales"].round(2)
    table["avg_monthly_sales"] = table["avg_monthly_sales"].round(2)
    st.dataframe(
        table.rename(
            columns={
                "sub_category": "Sub-category",
                "demand_cluster": "Demand cluster",
                "total_sales": "Total sales",
                "avg_monthly_sales": "Avg monthly sales",
                "active_months": "Active months",
            }
        ),
        use_container_width=True,
    )


def main() -> None:
    st.sidebar.title("Sales Analytics")
    uploaded_file = st.sidebar.file_uploader("Upload sales dataset", type=["csv"])

    upload_error = None
    if uploaded_file is not None:
        try:
            data = load_uploaded_sales_data(uploaded_file.name, uploaded_file.getvalue())
            source = uploaded_file.name
        except Exception as error:
            data, source = load_sales_data()
            upload_error = str(error)
    else:
        data, source = load_sales_data()

    st.sidebar.caption(f"Data source: {source}")
    if upload_error:
        st.sidebar.error(f"Upload issue: {upload_error}")
        st.sidebar.info("Using fallback data until a valid CSV is uploaded.")

    with st.sidebar.expander("CSV columns needed"):
        st.write("Order Date or Date")
        st.write("Sales")
        st.write("Region")
        st.write("Category")
        st.write("Sub-Category")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Sales Overview Dashboard",
            "Forecast Explorer",
            "Anomaly Report",
            "Product Demand Segments",
        ],
    )

    if page == "Sales Overview Dashboard":
        sales_overview_page(data)
    elif page == "Forecast Explorer":
        forecast_page(data)
    elif page == "Anomaly Report":
        anomaly_page(data)
    else:
        demand_segments_page(data)


if __name__ == "__main__":
    main()
