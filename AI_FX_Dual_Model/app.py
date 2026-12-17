from __future__ import annotations
import csv
import io
import os
import sqlite3
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests
from flask import Flask, Response, jsonify, render_template, request

from fx_models import train_and_forecast
from strategy_engine import run_backtest, build_recommendation

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "fx_advisor.db")
API_BASE = "https://api.frankfurter.dev/v2"
CURRENCIES = {"USD": "美元", "JPY": "日圓", "EUR": "歐元"}
SOURCE_NAME = "Frankfurter API v2（參考匯率）"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS exchange_rates (
                rate_date TEXT NOT NULL,
                currency TEXT NOT NULL,
                rate REAL NOT NULL,
                base_currency TEXT NOT NULL DEFAULT 'TWD',
                source TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY (rate_date, currency, base_currency)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                currency TEXT NOT NULL,
                model_name TEXT NOT NULL,
                last_rate_date TEXT NOT NULL,
                last_rate REAL NOT NULL,
                predicted_rate REAL NOT NULL,
                holdout_mae REAL,
                cv_mae REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS strategy_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                currency TEXT NOT NULL,
                amount_twd REAL NOT NULL,
                horizon_days INTEGER NOT NULL,
                risk_profile TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        """)
        conn.commit()

def fetch_history(start_date: date, end_date: date) -> list[dict[str, Any]]:
    params = {
        "base": "TWD",
        "quotes": ",".join(CURRENCIES.keys()),
        "from": start_date.isoformat(),
        "to": end_date.isoformat(),
    }
    response = requests.get(f"{API_BASE}/rates", params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict):
        if payload.get("message"):
            raise RuntimeError(payload["message"])
        rows = payload.get("data", [])
        if not rows and payload.get("date") and payload.get("quote"):
            rows = [payload]
    elif isinstance(payload, list):
        rows = payload
    else:
        raise RuntimeError("匯率 API 回傳格式不符合預期。")

    fetched_at = datetime.now().astimezone().isoformat(timespec="seconds")
    clean = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        currency, rate_date, rate = str(row.get("quote", "")).upper(), row.get("date"), row.get("rate")
        if currency not in CURRENCIES or not rate_date or rate is None:
            continue
        try:
            date.fromisoformat(str(rate_date))
            value = float(rate)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            clean.append({
                "rate_date": str(rate_date), "currency": currency, "rate": value,
                "source": SOURCE_NAME, "fetched_at": fetched_at,
            })
    if not clean:
        raise RuntimeError("API 沒有回傳 USD、JPY、EUR 的有效資料，請確認日期區間或稍後重試。")
    return clean

def save_rates(rows):
    with get_connection() as conn:
        conn.executemany("""
            INSERT INTO exchange_rates
                (rate_date, currency, rate, base_currency, source, fetched_at)
            VALUES (:rate_date, :currency, :rate, 'TWD', :source, :fetched_at)
            ON CONFLICT(rate_date, currency, base_currency)
            DO UPDATE SET rate=excluded.rate, source=excluded.source,
                          fetched_at=excluded.fetched_at
        """, rows)
        conn.commit()
    return len(rows)

def load_series(currency):
    currency = currency.upper()
    if currency not in CURRENCIES:
        raise ValueError("不支援的幣別。")
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT rate_date, rate FROM exchange_rates
            WHERE currency=? AND base_currency='TWD' ORDER BY rate_date
        """, (currency,)).fetchall()
    if not rows:
        return pd.Series(dtype=float, name=currency)
    frame = pd.DataFrame([dict(row) for row in rows])
    frame["rate_date"] = pd.to_datetime(frame["rate_date"])
    frame = frame.drop_duplicates("rate_date").sort_values("rate_date")
    return pd.Series(frame["rate"].astype(float).values,
                     index=frame["rate_date"], name=currency, dtype=float)

def latest_rate_info(currency):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT rate_date, rate, source, fetched_at FROM exchange_rates
            WHERE currency=? AND base_currency='TWD'
            ORDER BY rate_date DESC LIMIT 2
        """, (currency,)).fetchall()
    if not rows:
        return None
    latest = dict(rows[0])
    previous = dict(rows[1]) if len(rows) > 1 else None
    latest["previous_rate"] = previous["rate"] if previous else None
    latest["change_pct"] = (
        (latest["rate"] / previous["rate"] - 1) * 100
        if previous and previous["rate"] else None
    )
    return latest

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/dashboard")
def dashboard():
    cards, total = {}, 0
    for currency, name in CURRENCIES.items():
        info, series = latest_rate_info(currency), load_series(currency)
        total += len(series)
        cards[currency] = {"name": name, "latest": info, "observations": int(len(series))}
    return jsonify({
        "currencies": cards, "total_observations": total,
        "source": SOURCE_NAME, "has_data": total > 0,
    })

@app.post("/api/sync")
def sync_rates():
    body = request.get_json(silent=True) or {}
    try:
        years = int(body.get("years", 3))
    except (TypeError, ValueError):
        years = 3
    if years not in (1, 3, 5):
        years = 3
    end_date = date.today()
    start_date = end_date - timedelta(days=365 * years)
    try:
        rows = fetch_history(start_date, end_date)
        saved = save_rates(rows)
        counts = {c: sum(1 for row in rows if row["currency"] == c) for c in CURRENCIES}
        return jsonify({
            "success": True, "received_rows": len(rows), "saved_rows": saved,
            "by_currency": counts, "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(), "source": SOURCE_NAME,
        })
    except requests.RequestException as exc:
        return jsonify({
            "success": False, "error": f"無法連線至匯率資料來源：{exc}",
            "hint": "請確認網路連線，或稍後再按一次同步。",
        }), 502
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

@app.get("/api/history")
def history():
    currency = request.args.get("currency", "USD").upper()
    if currency not in CURRENCIES:
        return jsonify({"error": "不支援的幣別。"}), 400
    try:
        days = int(request.args.get("days", "365"))
    except ValueError:
        days = 365
    days = min(max(days, 30), 1825)
    series = load_series(currency)
    if series.empty:
        return jsonify({"currency": currency, "data": [], "message": "尚無資料，請先同步歷史匯率。"})
    cutoff = pd.Timestamp(date.today() - timedelta(days=days))
    sliced = series[series.index >= cutoff]
    data = [{"date": idx.strftime("%Y-%m-%d"), "rate": round(float(v), 10)}
            for idx, v in sliced.items()]
    return jsonify({
        "currency": currency, "base": "TWD", "quote": currency,
        "quote_convention": f"1 TWD = x {currency}", "data": data, "count": len(data),
    })


@app.post("/api/train")
def train_model():
    body = request.get_json(silent=True) or {}
    currency = str(body.get("currency", "USD")).upper()
    try:
        horizon = int(body.get("horizon_days", 5))
    except (TypeError, ValueError):
        horizon = 5
    if currency not in CURRENCIES:
        return jsonify({"success": False, "error": "不支援的幣別。"}), 400
    if horizon not in (5, 20):
        return jsonify({"success": False, "error": "預測期間僅支援 5 或 20 個交易日。"}), 400
    series = load_series(currency)
    try:
        result = train_and_forecast(series, currency, horizon)
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO model_predictions
                (created_at,currency,model_name,last_rate_date,last_rate,
                 predicted_rate,holdout_mae,cv_mae)
                VALUES (?,?,?,?,?,?,?,?)
            """, (
                datetime.now().astimezone().isoformat(timespec="seconds"),
                currency, result["best_model"], result["latest_date"],
                result["current_rate"], result["predicted_rate"],
                result["best_holdout_mae"], result["best_cv_mae"],
            ))
            conn.commit()
        return jsonify({"success": True, **result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.post("/api/strategy")
def strategy():
    body = request.get_json(silent=True) or {}
    currency = str(body.get("currency", "USD")).upper()
    if currency not in CURRENCIES:
        return jsonify({"success": False, "error": "不支援的幣別。"}), 400

    try:
        amount = float(body.get("amount_twd", 30000))
        horizon = int(body.get("horizon_days", 20))
        fee = float(body.get("fee_twd", 0))
        target_pct = float(body.get("target_pct", 0.5))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "金額、期限或費用格式不正確。"}), 400

    risk = str(body.get("risk_profile", "balanced"))
    if amount <= 0 or amount > 100_000_000:
        return jsonify({"success": False, "error": "換匯金額需大於 0，且不可超過 100,000,000 元。"}), 400
    if horizon not in (5, 20):
        return jsonify({"success": False, "error": "期限請選擇 5 或 20 個交易日。"}), 400
    if fee < 0 or fee > amount:
        return jsonify({"success": False, "error": "單次換匯手續費不可小於 0 或大於總金額。"}), 400
    if not 0 <= target_pct <= 10:
        return jsonify({"success": False, "error": "目標匯率門檻需介於 0% 至 10%。"}), 400
    if risk not in ("conservative", "balanced", "aggressive"):
        return jsonify({"success": False, "error": "風險偏好選項不正確。"}), 400

    series = load_series(currency)
    if len(series) < 160:
        return jsonify({
            "success": False,
            "error": "歷史資料不足。請先同步近 3～5 年歷史匯率資料。",
        }), 400

    forecast = None
    forecast_error = None
    try:
        forecast = train_and_forecast(series, currency, horizon)
    except Exception as exc:
        forecast_error = str(exc)

    try:
        backtest = run_backtest(
            series=series,
            amount_twd=amount,
            horizon_days=horizon,
            fee_twd=fee,
            target_pct=target_pct,
            risk_profile=risk,
        )
        recommendation = build_recommendation(
            risk_profile=risk,
            forecast=forecast,
            backtest=backtest,
            amount_twd=amount,
            horizon_days=horizon,
            target_pct=target_pct,
        )
        payload = {
            "success": True,
            "currency": currency,
            "currency_name": CURRENCIES[currency],
            "amount_twd": amount,
            "horizon_days": horizon,
            "fee_twd": fee,
            "risk_profile": risk,
            "backtest": backtest,
            "recommendation": recommendation,
            "forecast": forecast,
            "forecast_error": forecast_error,
            "disclaimer": (
                "此為模型預測與歷史情境回測，不代表未來匯率或實際成交金額；"
                "未納入銀行買賣價差、額外稅費及實際交易限制。"
            ),
        }
        import json
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO strategy_runs
                (created_at,currency,amount_twd,horizon_days,risk_profile,recommendation,result_json)
                VALUES (?,?,?,?,?,?,?)
            """, (
                datetime.now().astimezone().isoformat(timespec="seconds"),
                currency, amount, horizon, risk, recommendation["strategy_label"],
                json.dumps(payload, ensure_ascii=False),
            ))
            conn.commit()
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

@app.get("/api/export")
def export_csv():
    currency = request.args.get("currency", "USD").upper()
    if currency not in CURRENCIES:
        return jsonify({"error": "不支援的幣別。"}), 400
    series = load_series(currency)
    if series.empty:
        return jsonify({"error": "沒有可匯出的資料。"}), 404
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["日期", "基準幣別", "目標幣別", "匯率", "資料來源"])
    for idx, value in series.items():
        writer.writerow([idx.strftime("%Y-%m-%d"), "TWD", currency, f"{value:.10f}", SOURCE_NAME])
    filename = f"exchange_rates_TWD_{currency}.csv"
    return Response("\ufeff" + output.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})

@app.get("/api/predictions")
def prediction_history():
    currency = request.args.get("currency", "USD").upper()
    if currency not in CURRENCIES:
        return jsonify({"error": "不支援的幣別。"}), 400
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT created_at,model_name,last_rate_date,last_rate,predicted_rate,holdout_mae,cv_mae
            FROM model_predictions WHERE currency=? ORDER BY id DESC LIMIT 20
        """, (currency,)).fetchall()
    return jsonify({"data": [dict(row) for row in rows]})

init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
