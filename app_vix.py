from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import StringIO
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import urllib3
from plotly.subplots import make_subplots
from requests import Response
from requests.exceptions import SSLError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


APP_TITLE = "VIX Term Structure Market Signal"
HORIZONS = (1, 5, 20)
HISTORY_WINDOWS = ("1y", "3y", "5y", "10y")
DEFAULT_HISTORY_WINDOW = "5y"
DEFAULT_TARGET = "SPY"
TRAIN_WINDOW = 756
MIN_TRAIN_WINDOW = 504
REQUEST_TIMEOUT = 20
YAHOO_CHART_BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
VIXCENTRAL_BASE_URL = "http://vixcentral.com"
VIXCENTRAL_LIVE_URL = f"{VIXCENTRAL_BASE_URL}/ajax_update"
VIXCENTRAL_HISTORICAL_URL = f"{VIXCENTRAL_BASE_URL}/ajax_historical"
CBOE_CSV_BASE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices"

YAHOO_SYMBOLS = {
    "SPY": "spy_close",
    "^GSPC": "gspc_close",
    "^VIX": "vix",
    "^VIX9D": "vix9d",
    "^VIX3M": "vix3m",
    "^VIX6M": "vix6m",
}

CBOE_INDEX_FILES = {
    "vix": "VIX_History.csv",
    "vix9d": "VIX9D_History.csv",
    "vix3m": "VIX3M_History.csv",
    "vix6m": "VIX6M_History.csv",
}

FEATURE_COLUMNS = [
    "vix_pct",
    "vix_z",
    "vix_roc_5",
    "vix_roc_20",
    "vix_vix3m_ratio",
    "vix9d_vix_ratio",
    "vix3m_vix6m_ratio",
    "spy_ret_5",
    "spy_ret_20",
    "spy_drawdown_20",
    "spy_drawdown_63",
    "stress_score",
    "complacency_score",
]

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass(frozen=True)
class FetchResult:
    response: Response | None
    log: dict[str, Any]


def _period_start(history_window: str) -> pd.Timestamp:
    years = int(history_window.lower().replace("y", ""))
    return pd.Timestamp.today().normalize() - pd.DateOffset(years=years)


def _request_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    source: str,
    timeout: int = REQUEST_TIMEOUT,
) -> FetchResult:
    prepared_url = requests.Request("GET", url, params=params).prepare().url or url
    request_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "*/*",
    }
    if headers:
        request_headers.update(headers)

    log: dict[str, Any] = {
        "source": source,
        "url": prepared_url,
        "status": "pending",
        "http_status": None,
        "rows": None,
        "ssl_fallback": False,
        "message": "",
    }

    try:
        response = requests.get(
            url,
            params=params,
            headers=request_headers,
            timeout=timeout,
            verify=True,
        )
        log["http_status"] = response.status_code
        response.raise_for_status()
        log["status"] = "ok"
        return FetchResult(response=response, log=log)
    except SSLError as exc:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        log["ssl_fallback"] = True
        log["message"] = f"SSL verification failed, retried without verification: {exc}"
        try:
            response = requests.get(
                url,
                params=params,
                headers=request_headers,
                timeout=timeout,
                verify=False,
            )
            log["http_status"] = response.status_code
            response.raise_for_status()
            log["status"] = "ok"
            return FetchResult(response=response, log=log)
        except Exception as fallback_exc:  # noqa: BLE001 - diagnostics should retain exact fetch failure.
            log["status"] = "error"
            log["message"] = f"{log['message']} | fallback failed: {fallback_exc}"
            return FetchResult(response=None, log=log)
    except Exception as exc:  # noqa: BLE001 - diagnostics should retain exact fetch failure.
        log["status"] = "error"
        log["message"] = str(exc)
        return FetchResult(response=None, log=log)


def _clean_series(values: list[Any] | tuple[Any, ...] | np.ndarray) -> list[float]:
    cleaned: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            cleaned.append(np.nan)
            continue
        cleaned.append(number if number > 0 else np.nan)
    return cleaned


def _fetch_yahoo_chart(symbol: str, history_window: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    alias = YAHOO_SYMBOLS.get(symbol, symbol.lower().replace("^", "").replace("-", "_"))
    url = f"{YAHOO_CHART_BASE_URL}/{quote(symbol, safe='')}"
    result = _request_get(
        url,
        params={"range": history_window, "interval": "1d", "events": "history", "includeAdjustedClose": "true"},
        source=f"Yahoo {symbol}",
    )
    log = result.log
    if result.response is None:
        return pd.DataFrame(columns=[alias]), log

    try:
        payload = result.response.json()
        chart = payload.get("chart", {})
        if chart.get("error"):
            raise ValueError(chart["error"])
        chart_result = chart["result"][0]
        timestamps = chart_result.get("timestamp") or []
        indicators = chart_result.get("indicators", {})
        quote_data = (indicators.get("quote") or [{}])[0]
        adj_data = (indicators.get("adjclose") or [{}])[0]
        closes = adj_data.get("adjclose") or quote_data.get("close") or []
        if not timestamps or not closes:
            raise ValueError("Yahoo response did not include daily close data.")

        index = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("America/New_York").date
        frame = pd.DataFrame({alias: closes}, index=pd.to_datetime(index))
        frame[alias] = pd.to_numeric(frame[alias], errors="coerce")
        frame = frame.dropna().sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        log["rows"] = int(len(frame))
        return frame, log
    except Exception as exc:  # noqa: BLE001 - the UI reports parser failures.
        log["status"] = "error"
        log["message"] = f"Yahoo parse failed: {exc}"
        return pd.DataFrame(columns=[alias]), log


def _fetch_cboe_csv(alias: str, history_window: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    file_name = CBOE_INDEX_FILES[alias]
    url = f"{CBOE_CSV_BASE_URL}/{file_name}"
    result = _request_get(url, source=f"CBOE {alias.upper()}")
    log = result.log
    if result.response is None:
        return pd.DataFrame(columns=[alias]), log

    try:
        frame = pd.read_csv(StringIO(result.response.text))
        date_col = "DATE" if "DATE" in frame.columns else "Date"
        close_col = "CLOSE" if "CLOSE" in frame.columns else "Close"
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
        frame[alias] = pd.to_numeric(frame[close_col], errors="coerce")
        frame = frame.dropna(subset=[date_col, alias]).set_index(date_col)[[alias]].sort_index()
        frame = frame.loc[frame.index >= _period_start(history_window)]
        frame = frame[~frame.index.duplicated(keep="last")]
        log["rows"] = int(len(frame))
        return frame, log
    except Exception as exc:  # noqa: BLE001 - the UI reports parser failures.
        log["status"] = "error"
        log["message"] = f"CBOE CSV parse failed: {exc}"
        return pd.DataFrame(columns=[alias]), log


@st.cache_data(ttl=900, show_spinner=False)
def load_market_bundle(history_window: str = DEFAULT_HISTORY_WINDOW, target: str = DEFAULT_TARGET) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    logs: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    symbols = dict(YAHOO_SYMBOLS)
    if target.upper() != "SPY":
        symbols[target] = "target_close"

    for symbol, alias in symbols.items():
        frame, log = _fetch_yahoo_chart(symbol, history_window)
        logs.append(log)
        if frame.empty and alias in CBOE_INDEX_FILES:
            frame, fallback_log = _fetch_cboe_csv(alias, history_window)
            fallback_log["message"] = f"Yahoo fallback used. {fallback_log.get('message', '')}".strip()
            logs.append(fallback_log)
        if not frame.empty:
            frames.append(frame.rename(columns={frame.columns[0]: alias}))

    if not frames:
        return pd.DataFrame(), logs

    market = pd.concat(frames, axis=1).sort_index()
    market = market[~market.index.duplicated(keep="last")]
    market = market.ffill(limit=5)
    required_price_col = "spy_close" if target.upper() == "SPY" else "target_close"
    required_columns = [required_price_col, "vix"]
    available_required = [col for col in required_columns if col in market.columns]
    if available_required:
        market = market.dropna(subset=available_required)
    market = market.loc[market.index >= _period_start(history_window)]
    return market, logs


def load_market_data(history_window: str = DEFAULT_HISTORY_WINDOW, target: str = DEFAULT_TARGET) -> pd.DataFrame:
    market, _ = load_market_bundle(history_window, target)
    return market


@st.cache_data(ttl=60, show_spinner=False)
def load_vixcentral_live_curve() -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    headers = {
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Referer": f"{VIXCENTRAL_BASE_URL}/",
        "X-Requested-With": "XMLHttpRequest",
    }
    result = _request_get(VIXCENTRAL_LIVE_URL, headers=headers, source="VIXCentral live curve")
    log = result.log
    if result.response is None:
        return pd.DataFrame(), {}, [log]

    try:
        payload = result.response.json()
        if not isinstance(payload, list) or len(payload) < 12 or not isinstance(payload[0], list):
            raise ValueError("Unexpected VIXCentral live payload.")
        months = payload[0]
        last = _clean_series(payload[2])
        bid = _clean_series(payload[4])
        ask = _clean_series(payload[6])
        high = _clean_series(payload[5])
        low = _clean_series(payload[7])

        curve = pd.DataFrame(
            {
                "month": months,
                "last": last,
                "bid": bid,
                "ask": ask,
                "high": high,
                "low": low,
            }
        )
        curve = curve.dropna(subset=["last"], how="all")
        spot = float(payload[8][0]) if payload[8] else np.nan
        vix3m = float(payload[9][0]) if payload[9] else np.nan
        vix9d = float(payload[10][0]) if payload[10] else np.nan
        vix6m = float(payload[11][0]) if payload[11] else np.nan
        f1 = float(curve["last"].iloc[0]) if not curve.empty else np.nan
        f2 = float(curve["last"].iloc[1]) if len(curve) > 1 else np.nan
        summary = {
            "vix": spot,
            "vix9d": vix9d,
            "vix3m": vix3m,
            "vix6m": vix6m,
            "f1": f1,
            "f2": f2,
            "f1_f2_contango": (f2 / f1 - 1.0) * 100 if f1 > 0 and f2 > 0 else np.nan,
            "spot_f1_spread": (f1 / spot - 1.0) * 100 if spot > 0 and f1 > 0 else np.nan,
        }
        log["rows"] = int(len(curve))
        return curve, summary, [log]
    except Exception as exc:  # noqa: BLE001 - diagnostics should retain parser failure.
        log["status"] = "error"
        log["message"] = f"VIXCentral live parse failed: {exc}"
        return pd.DataFrame(), {}, [log]


@st.cache_data(ttl=3600, show_spinner=False)
def load_vixcentral_historical_curve(selected_date: date) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    headers = {
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Referer": f"{VIXCENTRAL_BASE_URL}/",
        "X-Requested-With": "XMLHttpRequest",
    }
    result = _request_get(
        VIXCENTRAL_HISTORICAL_URL,
        params={"n1": selected_date.isoformat()},
        headers=headers,
        source="VIXCentral historical curve",
    )
    log = result.log
    if result.response is None:
        return pd.DataFrame(), [log]

    try:
        payload = result.response.json()
        if payload == "error":
            log["status"] = "empty"
            log["message"] = "VIXCentral returned no curve for this date."
            log["rows"] = 0
            return pd.DataFrame(), [log]
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError("Unexpected VIXCentral historical payload.")
        start_month = int(payload[0])
        values = _clean_series(payload[1:])
        labels = [MONTH_NAMES[(start_month - 1 + idx) % 12] for idx in range(len(values))]
        curve = pd.DataFrame({"month": labels, "value": values}).dropna(subset=["value"])
        log["rows"] = int(len(curve))
        return curve, [log]
    except Exception as exc:  # noqa: BLE001 - diagnostics should retain parser failure.
        log["status"] = "error"
        log["message"] = f"VIXCentral historical parse failed: {exc}"
        return pd.DataFrame(), [log]


def _rolling_percentile(series: pd.Series, window: int = 252, min_periods: int = 63) -> pd.Series:
    def pct_rank(values: np.ndarray) -> float:
        values = values[~np.isnan(values)]
        if len(values) == 0:
            return np.nan
        return float(np.mean(values <= values[-1]) * 100.0)

    return series.rolling(window=window, min_periods=min_periods).apply(pct_rank, raw=True)


def build_features(market: pd.DataFrame, target: str = DEFAULT_TARGET) -> pd.DataFrame:
    if market.empty:
        return market.copy()

    frame = market.copy()
    price_col = "spy_close" if target.upper() == "SPY" else "target_close"
    if price_col not in frame.columns:
        raise ValueError(f"Missing required price column: {price_col}")

    frame["vix_pct"] = _rolling_percentile(frame["vix"])
    frame["vix_z"] = (frame["vix"] - frame["vix"].rolling(252, min_periods=63).mean()) / frame["vix"].rolling(252, min_periods=63).std()
    frame["vix_roc_1"] = frame["vix"].pct_change(1) * 100.0
    frame["vix_roc_5"] = frame["vix"].pct_change(5) * 100.0
    frame["vix_roc_20"] = frame["vix"].pct_change(20) * 100.0

    frame["vix_vix3m_ratio"] = frame["vix"] / frame["vix3m"]
    frame["vix9d_vix_ratio"] = frame["vix9d"] / frame["vix"]
    frame["vix3m_vix6m_ratio"] = frame["vix3m"] / frame["vix6m"]
    frame["vix_vix3m_ratio_pct"] = _rolling_percentile(frame["vix_vix3m_ratio"])
    frame["vix9d_vix_ratio_pct"] = _rolling_percentile(frame["vix9d_vix_ratio"])
    frame["vix3m_vix6m_ratio_pct"] = _rolling_percentile(frame["vix3m_vix6m_ratio"])
    frame["vix_roc_5_pct"] = _rolling_percentile(frame["vix_roc_5"])

    frame["spy_ret_1"] = frame[price_col].pct_change(1)
    frame["spy_ret_5"] = frame[price_col].pct_change(5)
    frame["spy_ret_20"] = frame[price_col].pct_change(20)
    frame["spy_ret_20_pct"] = _rolling_percentile(frame["spy_ret_20"])
    frame["spy_drawdown_20"] = frame[price_col] / frame[price_col].rolling(20, min_periods=5).max() - 1.0
    frame["spy_drawdown_63"] = frame[price_col] / frame[price_col].rolling(63, min_periods=20).max() - 1.0
    frame["drawdown_pct"] = _rolling_percentile(-frame["spy_drawdown_63"])

    frame["stress_score"] = (
        0.35 * frame["vix_pct"]
        + 0.25 * frame["vix_vix3m_ratio_pct"]
        + 0.15 * frame["vix9d_vix_ratio_pct"]
        + 0.15 * frame["vix_roc_5_pct"]
        + 0.10 * frame["drawdown_pct"]
    )
    frame["complacency_score"] = (
        0.45 * (100.0 - frame["vix_pct"])
        + 0.35 * (100.0 - frame["vix_vix3m_ratio_pct"])
        + 0.20 * frame["spy_ret_20_pct"]
    )

    frame["bottom_candidate"] = (
        (frame["stress_score"] >= 75.0)
        & (frame["vix_roc_1"] < 0.0)
        & (frame["spy_drawdown_20"] <= -0.03)
    )
    frame["top_risk"] = (
        (frame["complacency_score"] >= 75.0)
        & (frame["vix_roc_1"] > 0.0)
        & (frame["spy_ret_20"] > 0.0)
    )

    frame["hindsight_low"] = frame[price_col].eq(frame[price_col].rolling(21, center=True, min_periods=15).min())
    frame["hindsight_high"] = frame[price_col].eq(frame[price_col].rolling(21, center=True, min_periods=15).max())

    for horizon in HORIZONS:
        frame[f"fwd_ret_{horizon}d"] = frame[price_col].shift(-horizon) / frame[price_col] - 1.0
        frame[f"fwd_up_{horizon}d"] = (frame[f"fwd_ret_{horizon}d"] > 0).astype(float)
        frame.loc[frame[f"fwd_ret_{horizon}d"].isna(), f"fwd_up_{horizon}d"] = np.nan

    return frame


def _fit_latest_probability(data: pd.DataFrame, horizon: int) -> float:
    label_col = f"fwd_up_{horizon}d"
    train_data = data[FEATURE_COLUMNS + [label_col]].dropna().tail(TRAIN_WINDOW)
    latest_features = data[FEATURE_COLUMNS].dropna().tail(1)
    if len(train_data) < MIN_TRAIN_WINDOW or latest_features.empty or train_data[label_col].nunique() < 2:
        return np.nan

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_data[FEATURE_COLUMNS])
    y_train = train_data[label_col].astype(int)
    model = LogisticRegression(class_weight="balanced", max_iter=500, solver="liblinear")
    model.fit(x_train, y_train)
    x_latest = scaler.transform(latest_features[FEATURE_COLUMNS])
    return float(model.predict_proba(x_latest)[0, 1])


def run_walk_forward(data: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    label_col = f"fwd_up_{horizon}d"
    return_col = f"fwd_ret_{horizon}d"
    model_data = data[FEATURE_COLUMNS + [label_col, return_col]].dropna()
    records: list[dict[str, Any]] = []

    for idx in range(MIN_TRAIN_WINDOW, len(model_data)):
        train_start = max(0, idx - TRAIN_WINDOW)
        train = model_data.iloc[train_start:idx]
        test = model_data.iloc[[idx]]
        if len(train) < MIN_TRAIN_WINDOW or train[label_col].nunique() < 2:
            continue

        scaler = StandardScaler()
        x_train = scaler.fit_transform(train[FEATURE_COLUMNS])
        y_train = train[label_col].astype(int)
        x_test = scaler.transform(test[FEATURE_COLUMNS])
        model = LogisticRegression(class_weight="balanced", max_iter=500, solver="liblinear")
        model.fit(x_train, y_train)
        probability = float(model.predict_proba(x_test)[0, 1])
        records.append(
            {
                "date": test.index[0],
                "prob_up": probability,
                "pred_up": int(probability >= 0.5),
                "actual_up": int(test[label_col].iloc[0]),
                "forward_return": float(test[return_col].iloc[0]),
            }
        )

    predictions = pd.DataFrame(records)
    if not predictions.empty:
        predictions = predictions.set_index("date").sort_index()

    latest_probability = _fit_latest_probability(data, horizon)
    metrics = {
        "horizon": f"{horizon}d",
        "samples": int(len(predictions)),
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "roc_auc": np.nan,
        "avg_forward_return": np.nan,
        "top_decile_return": np.nan,
        "bottom_decile_return": np.nan,
        "latest_probability": latest_probability,
    }

    if predictions.empty:
        return predictions, metrics

    y_true = predictions["actual_up"].astype(int)
    y_pred = predictions["pred_up"].astype(int)
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    if y_true.nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, predictions["prob_up"]))
    metrics["avg_forward_return"] = float(predictions["forward_return"].mean())

    if len(predictions) >= 20:
        top_threshold = predictions["prob_up"].quantile(0.9)
        bottom_threshold = predictions["prob_up"].quantile(0.1)
        metrics["top_decile_return"] = float(predictions.loc[predictions["prob_up"] >= top_threshold, "forward_return"].mean())
        metrics["bottom_decile_return"] = float(predictions.loc[predictions["prob_up"] <= bottom_threshold, "forward_return"].mean())

    return predictions, metrics


@st.cache_data(ttl=900, show_spinner=False)
def run_all_walk_forward(feature_data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    metrics_rows: list[dict[str, Any]] = []
    predictions_by_horizon: dict[str, pd.DataFrame] = {}
    for horizon in HORIZONS:
        predictions, metrics = run_walk_forward(feature_data, horizon)
        metrics_rows.append(metrics)
        predictions_by_horizon[f"{horizon}d"] = predictions
    return pd.DataFrame(metrics_rows), predictions_by_horizon


def _fmt_number(value: Any, decimals: int = 2, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):,.{decimals}f}{suffix}"


def _fmt_percent(value: Any, decimals: int = 1, already_percent: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    number = float(value if already_percent else value * 100.0)
    return f"{number:.{decimals}f}%"


def _latest_feature_row(feature_data: pd.DataFrame) -> pd.Series:
    usable = feature_data.dropna(subset=["spy_close", "vix"])
    if usable.empty:
        return pd.Series(dtype=float)
    return usable.iloc[-1]


def _render_ssl_warnings(logs: list[dict[str, Any]]) -> None:
    if any(log.get("ssl_fallback") for log in logs):
        st.warning("일부 HTTPS 데이터 소스에서 인증서 검증이 실패해 `verify=False`로 1회 재시도했습니다. 사내 프록시나 로컬 인증서 체인을 확인하세요.")


def _live_curve_chart(live_curve: pd.DataFrame, live_summary: dict[str, Any]) -> go.Figure:
    labels = ["VIX Spot"] + live_curve["month"].astype(str).tolist()
    values = [live_summary.get("vix", np.nan)] + live_curve["last"].tolist()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=values,
            mode="lines+markers",
            name="Spot and futures",
            line={"color": "#2563eb", "width": 3},
        )
    )
    if {"bid", "ask"}.issubset(live_curve.columns):
        fig.add_trace(
            go.Scatter(
                x=live_curve["month"],
                y=live_curve["bid"],
                mode="markers",
                name="Bid",
                marker={"color": "#94a3b8", "symbol": "line-ew"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=live_curve["month"],
                y=live_curve["ask"],
                mode="markers",
                name="Ask",
                marker={"color": "#64748b", "symbol": "line-ew"},
            )
        )
    fig.update_layout(
        height=430,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        yaxis_title="Volatility",
        legend_orientation="h",
    )
    return fig


def _historical_curve_chart(historical_curve: pd.DataFrame, selected_date: date) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=historical_curve["month"],
            y=historical_curve["value"],
            mode="lines+markers",
            name=selected_date.isoformat(),
            line={"color": "#0f766e", "width": 3},
        )
    )
    fig.update_layout(
        height=330,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        yaxis_title="Volatility",
        title=f"Historical curve: {selected_date.isoformat()}",
    )
    return fig


def _market_signal_chart(feature_data: pd.DataFrame) -> go.Figure:
    plot_data = feature_data.dropna(subset=["spy_close", "vix"]).copy()
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.52, 0.24, 0.24],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}], [{"secondary_y": False}]],
    )
    fig.add_trace(
        go.Scatter(x=plot_data.index, y=plot_data["spy_close"], name="SPY", line={"color": "#111827", "width": 2}),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=plot_data.index, y=plot_data["vix"], name="VIX", line={"color": "#dc2626", "width": 1.5}),
        row=1,
        col=1,
        secondary_y=True,
    )

    bottom = plot_data[plot_data["bottom_candidate"].fillna(False)]
    top = plot_data[plot_data["top_risk"].fillna(False)]
    hindsight_low = plot_data[plot_data["hindsight_low"].fillna(False)]
    hindsight_high = plot_data[plot_data["hindsight_high"].fillna(False)]
    fig.add_trace(
        go.Scatter(
            x=bottom.index,
            y=bottom["spy_close"],
            name="Bottom candidate",
            mode="markers",
            marker={"color": "#16a34a", "size": 10, "symbol": "triangle-up"},
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=top.index,
            y=top["spy_close"],
            name="Top risk",
            mode="markers",
            marker={"color": "#f97316", "size": 10, "symbol": "triangle-down"},
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hindsight_low.index,
            y=hindsight_low["spy_close"],
            name="Hindsight low",
            mode="markers",
            marker={"color": "rgba(22, 163, 74, 0.35)", "size": 7, "symbol": "circle-open"},
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hindsight_high.index,
            y=hindsight_high["spy_close"],
            name="Hindsight high",
            mode="markers",
            marker={"color": "rgba(249, 115, 22, 0.35)", "size": 7, "symbol": "circle-open"},
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(x=plot_data.index, y=plot_data["stress_score"], name="Stress score", line={"color": "#be123c"}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=plot_data.index, y=plot_data["complacency_score"], name="Complacency score", line={"color": "#0891b2"}),
        row=2,
        col=1,
    )
    fig.add_hline(y=75, line_dash="dot", line_color="#94a3b8", row=2, col=1)

    fig.add_trace(
        go.Scatter(x=plot_data.index, y=plot_data["vix_vix3m_ratio"], name="VIX/VIX3M", line={"color": "#7c3aed"}),
        row=3,
        col=1,
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#94a3b8", row=3, col=1)

    fig.update_layout(
        height=760,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        legend_orientation="h",
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="SPY", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="VIX", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Score", range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="Ratio", row=3, col=1)
    return fig


def _walk_forward_probability_chart(predictions_by_horizon: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    colors = {"1d": "#2563eb", "5d": "#0f766e", "20d": "#f97316"}
    for horizon, predictions in predictions_by_horizon.items():
        if predictions.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=predictions.index,
                y=predictions["prob_up"],
                name=horizon,
                line={"color": colors.get(horizon, "#475569")},
            )
        )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#94a3b8")
    fig.update_layout(
        height=420,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        yaxis_title="Predicted up probability",
        yaxis_tickformat=".0%",
        legend_orientation="h",
        hovermode="x unified",
    )
    return fig


def _decile_chart(metrics: pd.DataFrame) -> go.Figure:
    chart_data = metrics.copy()
    for col in ["avg_forward_return", "top_decile_return", "bottom_decile_return"]:
        chart_data[col] = chart_data[col] * 100.0
    fig = go.Figure()
    fig.add_trace(go.Bar(x=chart_data["horizon"], y=chart_data["avg_forward_return"], name="All samples"))
    fig.add_trace(go.Bar(x=chart_data["horizon"], y=chart_data["top_decile_return"], name="Top probability decile"))
    fig.add_trace(go.Bar(x=chart_data["horizon"], y=chart_data["bottom_decile_return"], name="Bottom probability decile"))
    fig.update_layout(
        barmode="group",
        height=360,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        yaxis_title="Forward return (%)",
        legend_orientation="h",
    )
    return fig


def _render_live_curve_tab(feature_data: pd.DataFrame) -> list[dict[str, Any]]:
    live_curve, live_summary, logs = load_vixcentral_live_curve()
    all_logs = list(logs)
    _render_ssl_warnings(all_logs)

    latest = _latest_feature_row(feature_data)
    cols = st.columns(4)
    cols[0].metric("VIX", _fmt_number(live_summary.get("vix", latest.get("vix")), 2))
    cols[1].metric("VIX9D", _fmt_number(live_summary.get("vix9d", latest.get("vix9d")), 2))
    cols[2].metric("VIX3M", _fmt_number(live_summary.get("vix3m", latest.get("vix3m")), 2))
    cols[3].metric("VIX6M", _fmt_number(live_summary.get("vix6m", latest.get("vix6m")), 2))

    cols = st.columns(3)
    cols[0].metric("F1-F2 contango", _fmt_percent(live_summary.get("f1_f2_contango"), already_percent=True))
    cols[1].metric("Spot-F1 spread", _fmt_percent(live_summary.get("spot_f1_spread"), already_percent=True))
    cols[2].metric("VIX/VIX3M", _fmt_number(latest.get("vix_vix3m_ratio"), 3))

    if live_curve.empty:
        st.error("VIXCentral live curve를 불러오지 못했습니다.")
    else:
        st.plotly_chart(_live_curve_chart(live_curve, live_summary), use_container_width=True)
        st.dataframe(live_curve, use_container_width=True, hide_index=True)

    default_date = (pd.Timestamp.today().normalize() - pd.tseries.offsets.BDay(1)).date()
    selected_date = st.date_input("VIXCentral historical curve date", value=default_date, max_value=date.today())
    historical_curve, historical_logs = load_vixcentral_historical_curve(selected_date)
    all_logs += historical_logs
    if historical_curve.empty:
        st.info("선택한 날짜의 historical curve가 없거나 휴장일입니다.")
    else:
        st.plotly_chart(_historical_curve_chart(historical_curve, selected_date), use_container_width=True)
    return all_logs


def _render_market_signal_tab(feature_data: pd.DataFrame) -> None:
    latest = _latest_feature_row(feature_data)
    if latest.empty:
        st.error("시장 신호를 계산할 데이터가 부족합니다.")
        return

    cols = st.columns(5)
    cols[0].metric("SPY", _fmt_number(latest.get("spy_close"), 2), _fmt_percent(latest.get("spy_ret_1")))
    cols[1].metric("Stress", _fmt_number(latest.get("stress_score"), 1))
    cols[2].metric("Complacency", _fmt_number(latest.get("complacency_score"), 1))
    cols[3].metric("VIX percentile", _fmt_number(latest.get("vix_pct"), 1))
    cols[4].metric("20d drawdown", _fmt_percent(latest.get("spy_drawdown_20")))

    if bool(latest.get("bottom_candidate", False)):
        st.success("현재 조건은 `bottom_candidate`에 해당합니다. 높은 스트레스 이후 VIX가 꺾이는 구간입니다.")
    elif bool(latest.get("top_risk", False)):
        st.warning("현재 조건은 `top_risk`에 해당합니다. 낮은 변동성 구간에서 VIX가 상승 전환하는 구간입니다.")
    else:
        st.info("현재는 bottom/top 규칙 신호가 명확하지 않습니다.")

    st.plotly_chart(_market_signal_chart(feature_data), use_container_width=True)
    st.caption("Hindsight low/high marker는 시각화용 사후 표식이며 모델 입력에는 사용하지 않습니다.")


def _render_walk_forward_tab(feature_data: pd.DataFrame) -> None:
    metrics, predictions_by_horizon = run_all_walk_forward(feature_data)
    if metrics.empty:
        st.error("walk-forward 결과를 만들 수 없습니다.")
        return

    display_metrics = metrics.copy()
    for col in ["accuracy", "balanced_accuracy", "roc_auc", "latest_probability"]:
        display_metrics[col] = display_metrics[col].map(lambda value: _fmt_percent(value) if pd.notna(value) else "n/a")
    for col in ["avg_forward_return", "top_decile_return", "bottom_decile_return"]:
        display_metrics[col] = display_metrics[col].map(lambda value: _fmt_percent(value) if pd.notna(value) else "n/a")
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

    latest_cols = st.columns(3)
    for col, (_, row) in zip(latest_cols, metrics.iterrows()):
        probability = row["latest_probability"]
        label = "상승 우위" if pd.notna(probability) and probability >= 0.5 else "하락/중립 우위"
        col.metric(f"{row['horizon']} latest probability", _fmt_percent(probability), label)

    st.plotly_chart(_walk_forward_probability_chart(predictions_by_horizon), use_container_width=True)
    st.plotly_chart(_decile_chart(metrics), use_container_width=True)

    selected_horizon = st.selectbox("Prediction detail", list(predictions_by_horizon.keys()), index=1)
    selected_predictions = predictions_by_horizon[selected_horizon]
    if selected_predictions.empty:
        st.info(f"{selected_horizon}는 학습 표본이 부족해 상세 예측이 없습니다.")
    else:
        st.dataframe(selected_predictions.tail(100), use_container_width=True)


def _render_diagnostics_tab(feature_data: pd.DataFrame, logs: list[dict[str, Any]]) -> None:
    latest = _latest_feature_row(feature_data)
    cols = st.columns(4)
    cols[0].metric("Rows", f"{len(feature_data):,}")
    cols[1].metric("Start", feature_data.index.min().date().isoformat() if not feature_data.empty else "n/a")
    cols[2].metric("End", feature_data.index.max().date().isoformat() if not feature_data.empty else "n/a")
    cols[3].metric("Latest VIX", _fmt_number(latest.get("vix"), 2) if not latest.empty else "n/a")

    _render_ssl_warnings(logs)
    st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)

    with st.expander("Feature snapshot", expanded=False):
        snapshot_cols = ["spy_close", "vix", "vix9d", "vix3m", "vix6m", "stress_score", "complacency_score"]
        available = [col for col in snapshot_cols if col in feature_data.columns]
        st.dataframe(feature_data[available].tail(20), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption("VIX와 term structure 기반의 확률적 시장 상태 점검 도구입니다. 투자 조언이 아니며, 과거 성과는 미래 수익을 보장하지 않습니다.")

    with st.sidebar:
        st.header("Settings")
        history_window = st.selectbox("History window", HISTORY_WINDOWS, index=HISTORY_WINDOWS.index(DEFAULT_HISTORY_WINDOW))
        target = st.selectbox("Target", [DEFAULT_TARGET], index=0)
        st.write("Horizons: `1d`, `5d`, `20d`")
        if st.button("Refresh data", use_container_width=True):
            load_market_bundle.clear()
            load_vixcentral_live_curve.clear()
            load_vixcentral_historical_curve.clear()
            run_all_walk_forward.clear()
            st.rerun()

    with st.spinner("Loading market data..."):
        market_data, logs = load_market_bundle(history_window, target)
    if market_data.empty:
        st.error("시장 데이터를 불러오지 못했습니다. Diagnostics에서 원인을 확인하세요.")
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        return

    try:
        feature_data = build_features(market_data, target)
    except Exception as exc:  # noqa: BLE001 - Streamlit should show a concise failure.
        st.error(f"Feature 계산 실패: {exc}")
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        return

    tabs = st.tabs(["Live Curve", "Market Signal", "Walk-forward", "Diagnostics"])
    extra_logs: list[dict[str, Any]] = []
    with tabs[0]:
        extra_logs = _render_live_curve_tab(feature_data)
    with tabs[1]:
        _render_market_signal_tab(feature_data)
    with tabs[2]:
        _render_walk_forward_tab(feature_data)
    with tabs[3]:
        _render_diagnostics_tab(feature_data, logs + extra_logs)


if __name__ == "__main__":
    main()
