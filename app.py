import io
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


st.set_page_config(
    page_title="股票价格预测系统",
    page_icon="📈",
    layout="wide",
)


def normalize_col_name(col: str) -> str:
    """将列名转为便于匹配的标准形式。"""
    return col.strip().lower().replace("_", "").replace(" ", "")


def detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """自动识别日期列。优先按列名关键词，再按可解析程度判断。"""
    date_keywords = ["date", "日期", "time", "day", "datetime"]

    for col in df.columns:
        col_str = str(col)
        normalized = normalize_col_name(col_str)
        if any(k in normalized for k in date_keywords):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() >= max(3, int(len(df) * 0.5)):
                return col

    best_col = None
    best_score = 0
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        score = parsed.notna().sum()
        if score > best_score:
            best_score = score
            best_col = col

    if best_col is not None and best_score >= max(3, int(len(df) * 0.5)):
        return best_col
    return None


def detect_price_column(df: pd.DataFrame) -> Optional[str]:
    """自动识别价格列：Close、Adj Close、Price。"""
    candidates = ["adj close", "adjclose", "close", "price", "收盘", "价格"]
    normalized_to_original = {normalize_col_name(str(c)): c for c in df.columns}

    for key in candidates:
        key_norm = normalize_col_name(key)
        for norm_col, original_col in normalized_to_original.items():
            if key_norm in norm_col:
                series = pd.to_numeric(df[original_col], errors="coerce")
                if series.notna().sum() >= max(3, int(len(df) * 0.6)):
                    return original_col

    numeric_cols = []
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        valid_ratio = series.notna().mean()
        if valid_ratio > 0.8:
            numeric_cols.append((col, float(series.std(skipna=True))))

    if numeric_cols:
        numeric_cols.sort(key=lambda x: x[1], reverse=True)
        return numeric_cols[0][0]

    return None


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """读取 CSV 或 Excel。"""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("仅支持 CSV 或 Excel 文件。")


def prepare_data(df: pd.DataFrame, date_col: str, price_col: str) -> pd.DataFrame:
    """清洗并排序数据，返回标准化后的 DataFrame。"""
    cleaned = df[[date_col, price_col]].copy()
    cleaned.columns = ["Date", "Price"]
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned["Price"] = pd.to_numeric(cleaned["Price"], errors="coerce")
    cleaned = cleaned.dropna(subset=["Date", "Price"]).sort_values("Date").drop_duplicates("Date")
    return cleaned.reset_index(drop=True)


def train_models(data: pd.DataFrame) -> Tuple[LinearRegression, RandomForestRegressor]:
    """训练线性回归和随机森林。"""
    x = np.arange(len(data)).reshape(-1, 1)
    y = data["Price"].values

    lr_model = LinearRegression()
    rf_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2,
    )
    lr_model.fit(x, y)
    rf_model.fit(x, y)
    return lr_model, rf_model


def forecast_next_7_days(data: pd.DataFrame, lr_model, rf_model) -> pd.DataFrame:
    """预测未来 7 天。"""
    last_idx = len(data) - 1
    future_x = np.arange(last_idx + 1, last_idx + 8).reshape(-1, 1)
    future_dates = pd.date_range(start=data["Date"].iloc[-1] + pd.Timedelta(days=1), periods=7, freq="D")

    lr_pred = lr_model.predict(future_x)
    rf_pred = rf_model.predict(future_x)

    result = pd.DataFrame(
        {
            "Date": future_dates,
            "LinearRegression_Prediction": lr_pred,
            "RandomForest_Prediction": rf_pred,
            "Average_Prediction": (lr_pred + rf_pred) / 2,
        }
    )
    return result


def create_plot(history: pd.DataFrame, pred: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["Date"],
            y=history["Price"],
            mode="lines",
            name="历史价格",
            line=dict(color="#1f77b4", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred["Date"],
            y=pred["LinearRegression_Prediction"],
            mode="lines+markers",
            name="线性回归预测",
            line=dict(color="#ff7f0e", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred["Date"],
            y=pred["RandomForest_Prediction"],
            mode="lines+markers",
            name="随机森林预测",
            line=dict(color="#2ca02c", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred["Date"],
            y=pred["Average_Prediction"],
            mode="lines+markers",
            name="综合预测(均值)",
            line=dict(color="#d62728", width=3, dash="dash"),
        )
    )

    fig.update_layout(
        title="股票价格历史与未来 7 天预测",
        xaxis_title="日期",
        yaxis_title="价格",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def to_download_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    out = df.copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.to_csv(buffer, index=False, encoding="utf-8-sig")
    return buffer.getvalue().encode("utf-8-sig")


def main() -> None:
    st.title("📈 股票价格预测 Web 应用")
    st.caption("上传 CSV / Excel，自动识别日期和价格列，训练模型并预测未来 7 天。")

    with st.sidebar:
        st.markdown("### 使用说明")
        st.write("1. 上传含股票历史数据的文件")
        st.write("2. 自动识别日期列和价格列")
        st.write("3. 训练线性回归与随机森林")
        st.write("4. 查看预测图并下载结果")

    uploaded_file = st.file_uploader("上传股票数据文件（CSV 或 Excel）", type=["csv", "xlsx", "xls"])
    if not uploaded_file:
        st.info("请先上传文件开始分析。")
        return

    try:
        raw_df = read_uploaded_file(uploaded_file)
    except Exception as e:
        st.error(f"文件读取失败：{e}")
        return

    if raw_df.empty:
        st.error("上传文件为空，无法预测。")
        return

    date_col = detect_date_column(raw_df)
    price_col = detect_price_column(raw_df)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("识别到的日期列", str(date_col) if date_col else "未识别")
    with col2:
        st.metric("识别到的价格列", str(price_col) if price_col else "未识别")

    st.subheader("数据预览")
    st.dataframe(raw_df.head(20), use_container_width=True, height=320)

    if not date_col or not price_col:
        st.warning("未能自动识别关键列。请确保文件中包含日期列和收盘价/价格列。")
        return

    data = prepare_data(raw_df, date_col, price_col)
    if len(data) < 20:
        st.warning("可用数据少于 20 条，模型结果可能不稳定。建议提供更多历史数据。")
    if len(data) < 7:
        st.error("可用数据太少，至少需要 7 条有效数据。")
        return

    with st.spinner("正在训练模型并生成预测..."):
        lr_model, rf_model = train_models(data)
        pred_df = forecast_next_7_days(data, lr_model, rf_model)

    st.subheader("未来 7 天预测结果")
    display_pred = pred_df.copy()
    display_pred["Date"] = display_pred["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_pred, use_container_width=True)

    st.subheader("预测图表")
    fig = create_plot(data, pred_df)
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        label="下载预测结果 CSV",
        data=to_download_bytes(pred_df),
        file_name="stock_predictions_next_7_days.csv",
        mime="text/csv",
    )

    st.success("预测完成。你可以滚动查看图表并下载结果。")


if __name__ == "__main__":
    main()
