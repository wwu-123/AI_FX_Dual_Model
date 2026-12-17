from __future__ import annotations

import numpy as np
import pandas as pd

STRATEGY_IMMEDIATE = "立即換匯"
STRATEGY_WAIT = "等待目標匯率"
STRATEGY_SPLIT = "分批換匯"


def _net_foreign_amount(amount_twd: float, fee_twd: float, rate: float) -> float:
    return max(float(amount_twd) - float(fee_twd), 0.0) * float(rate)


def _split_weights(risk_profile: str) -> list[float]:
    return {
        "conservative": [0.50, 0.25, 0.25],
        "balanced": [1 / 3, 1 / 3, 1 / 3],
        "aggressive": [0.20, 0.30, 0.50],
    }[risk_profile]


def _simulate_window(rates, amount_twd, fee_twd, target_pct, risk_profile):
    n = len(rates)
    if n < 3:
        raise ValueError("每個回測區間至少需要 3 筆匯率。")

    # Strategy 1: convert all budget at the start of the window.
    immediate = _net_foreign_amount(amount_twd, fee_twd, rates[0])

    # Strategy 2: wait for a better TWD purchasing-power quote; otherwise convert at end.
    target_rate = float(rates[0]) * (1 + target_pct / 100)
    hit_indices = np.flatnonzero(np.asarray(rates[1:]) >= target_rate)
    wait_index = int(hit_indices[0] + 1) if len(hit_indices) else n - 1
    waiting = _net_foreign_amount(amount_twd, fee_twd, rates[wait_index])

    # Strategy 3: convert at beginning, middle and end.
    positions = [0, round((n - 1) / 2), n - 1]
    weights = _split_weights(risk_profile)
    split = sum(
        _net_foreign_amount(amount_twd * weights[i], fee_twd, rates[positions[i]])
        for i in range(3)
    )

    return {
        STRATEGY_IMMEDIATE: immediate,
        STRATEGY_WAIT: waiting,
        STRATEGY_SPLIT: split,
    }


def run_backtest(
    series: pd.Series,
    amount_twd: float,
    horizon_days: int,
    fee_twd: float = 0,
    target_pct: float = 0.5,
    risk_profile: str = "balanced",
) -> dict:
    if horizon_days not in (5, 20):
        raise ValueError("回測期限僅支援 5 或 20 個交易日。")
    if risk_profile not in ("conservative", "balanced", "aggressive"):
        raise ValueError("風險偏好設定不正確。")

    s = series.astype(float).sort_index().dropna()
    window_size = horizon_days
    if len(s) < window_size * 8:
        raise ValueError("可用歷史資料不足，請同步更長期間資料後再進行回測。")

    values = s.to_numpy(dtype=float)
    # Non-overlapping windows reduce dependence caused by reusing the same dates.
    starts = list(range(0, len(values) - window_size + 1, window_size))
    rows = [
        _simulate_window(
            values[start:start + window_size],
            amount_twd,
            fee_twd,
            target_pct,
            risk_profile,
        )
        for start in starts
    ]
    if not rows:
        raise ValueError("無法建立有效的歷史回測區間。")

    frame = pd.DataFrame(rows)
    immediate_mean = float(frame[STRATEGY_IMMEDIATE].mean())
    summaries = {}
    for strategy_name in frame.columns:
        avg = float(frame[strategy_name].mean())
        summaries[strategy_name] = {
            "average_received": avg,
            "median_received": float(frame[strategy_name].median()),
            "avg_difference_vs_immediate": avg - immediate_mean,
            "avg_difference_pct_vs_immediate": (
                (avg / immediate_mean - 1) * 100 if immediate_mean else 0.0
            ),
            "beat_immediate_windows_pct": float(
                (frame[strategy_name] > frame[STRATEGY_IMMEDIATE]).mean() * 100
            ),
        }

    return {
        "window_observations": int(window_size),
        "backtest_windows": int(len(rows)),
        "risk_profile": risk_profile,
        "split_weights_pct": [round(x * 100, 2) for x in _split_weights(risk_profile)],
        "target_threshold_pct": float(target_pct),
        "fee_twd_per_transaction": float(fee_twd),
        "strategies": summaries,
        "highest_historical_average_strategy": max(
            summaries, key=lambda name: summaries[name]["average_received"]
        ),
        "interpretation": (
            "採不重疊歷史區間回測。等待策略若在期限內未達目標，則於區間最後一筆資料執行；"
            "分批策略在起點、中點及期限終點執行，每次交易均扣除設定手續費。"
            "歷史回測不代表未來績效。"
        ),
    }


def _decision_thresholds(risk_profile: str) -> dict:
    # These are transparent course-project rules, not market-validated thresholds.
    return {
        "conservative": {
            "min_probability": 0.68,
            "min_balanced_accuracy": 0.50,
            "min_improvement_pp": 4.0,
        },
        "balanced": {
            "min_probability": 0.60,
            "min_balanced_accuracy": 0.45,
            "min_improvement_pp": 2.0,
        },
        "aggressive": {
            "min_probability": 0.55,
            "min_balanced_accuracy": 0.42,
            "min_improvement_pp": 0.5,
        },
    }[risk_profile]


def _execution_plan(strategy_key, amount_twd, horizon_days, risk_profile):
    if strategy_key == STRATEGY_IMMEDIATE:
        return [{
            "when": "今天",
            "allocation_pct": 100.0,
            "amount_twd": round(amount_twd, 2),
        }]

    if strategy_key == STRATEGY_WAIT:
        return [{
            "when": f"達到目標匯率時；若未達標則第 {horizon_days} 個交易日執行",
            "allocation_pct": 100.0,
            "amount_twd": round(amount_twd, 2),
        }]

    weights = _split_weights(risk_profile)
    labels = [
        "今天",
        f"約第 {max(2, round(horizon_days / 2))} 個交易日",
        f"第 {horizon_days} 個交易日",
    ]
    plan = []
    assigned = 0.0
    for i, weight in enumerate(weights):
        tranche = (
            round(amount_twd * weight, 2)
            if i < 2
            else round(amount_twd - assigned, 2)
        )
        assigned += tranche
        plan.append({
            "when": labels[i],
            "allocation_pct": round(weight * 100, 2),
            "amount_twd": tranche,
        })
    return plan


def build_recommendation(
    risk_profile: str,
    forecast: dict | None,
    backtest: dict,
    amount_twd: float,
    horizon_days: int,
    target_pct: float,
) -> dict:
    """
    Strategy selection uses classifier probabilities and validation metrics.
    Regression is used as a magnitude estimate and a contradiction check.
    """
    thresholds = _decision_thresholds(risk_profile)
    selected = STRATEGY_SPLIT
    signal_accepted = False
    reasons = []

    classification = forecast.get("classification") if forecast else None
    if not forecast or not classification:
        predicted_direction = "持平"
        confidence = 0.0
        probabilities = {"下降": 0.0, "持平": 1.0, "上升": 0.0}
        classifier_name = "無模型結果"
        cv_balanced_accuracy = None
        baseline_balanced_accuracy = None
        improvement_pp = None
        classifier_beats_baseline = False
        regression_direction = "不明確"
        regression_change = None
        reasons.append("目前沒有完整的雙模型結果，採分批換匯作為中性方案。")
    else:
        predicted_direction = classification["prediction"]
        confidence = float(classification["confidence"])
        probabilities = classification["probabilities"]
        classifier_name = classification["best_model"]
        cv_balanced_accuracy = classification["cv_balanced_accuracy"]
        baseline_balanced_accuracy = classification["baseline_cv_balanced_accuracy"]
        improvement_pp = float(classification["cv_improvement_pp"])
        classifier_beats_baseline = bool(classification["beats_baseline"])
        regression_direction = forecast["regression_direction"]
        regression_change = float(forecast["predicted_change_pct"])

        probability_ok = confidence >= thresholds["min_probability"]
        balanced_accuracy_ok = (
            cv_balanced_accuracy is not None
            and float(cv_balanced_accuracy) >= thresholds["min_balanced_accuracy"]
        )
        improvement_ok = improvement_pp >= thresholds["min_improvement_pp"]
        model_beats_baseline = classifier_beats_baseline

        # Regression may be neutral if the expected move is smaller than its error.
        # A clear opposite regression direction vetoes the classifier signal.
        regression_not_contradictory = (
            regression_direction == "不明確"
            or regression_direction == predicted_direction
            or predicted_direction == "持平"
        )

        signal_accepted = (
            predicted_direction in ("上升", "下降")
            and model_beats_baseline
            and probability_ok
            and balanced_accuracy_ok
            and improvement_ok
            and regression_not_contradictory
        )

        if not model_beats_baseline:
            reasons.append("分類模型在交叉驗證中未優於多數類別基準，不採用其方向性預測。")
        if not probability_ok:
            reasons.append(
                f"最高方向機率 {confidence:.1%} 未達門檻 {thresholds['min_probability']:.0%}。"
            )
        if not balanced_accuracy_ok:
            shown = "無法計算" if cv_balanced_accuracy is None else f"{cv_balanced_accuracy:.1%}"
            reasons.append(
                f"交叉驗證 Balanced Accuracy 為 {shown}，未達門檻 "
                f"{thresholds['min_balanced_accuracy']:.0%}。"
            )
        if not improvement_ok:
            reasons.append(
                f"相較多數類別基準的 Balanced Accuracy 改善 {improvement_pp:.2f} 個百分點，"
                f"未達門檻 {thresholds['min_improvement_pp']:.2f} 個百分點。"
            )
        if not regression_not_contradictory:
            reasons.append(
                f"回歸模型方向為「{regression_direction}」，與分類模型方向相反，因此不採用方向訊號。"
            )

        if signal_accepted and predicted_direction == "下降":
            selected = STRATEGY_IMMEDIATE
            reasons.append(
                "分類模型預測新台幣可兌換的外幣數量下降，且方向模型通過可靠度條件；"
                "因此建議考慮提早完成換匯。"
            )
        elif signal_accepted and predicted_direction == "上升":
            selected = STRATEGY_WAIT
            reasons.append(
                "分類模型預測新台幣可兌換的外幣數量上升，且方向模型通過可靠度條件；"
                "因此可設定目標匯率並等待，但需遵守最晚換匯期限。"
            )
        else:
            selected = STRATEGY_SPLIT
            if not reasons:
                reasons.append("分類模型預測持平，採分批換匯。")
            reasons.append("目前方向訊號未同時通過可靠度及交叉驗證條件，因此採分批換匯。")

    labels = {
        STRATEGY_IMMEDIATE: "AI 建議：立即換匯",
        STRATEGY_WAIT: "AI 建議：等待目標匯率",
        STRATEGY_SPLIT: "AI 建議：分批換匯",
    }
    descriptions = {
        STRATEGY_IMMEDIATE: "模型預測未來可兌換的外幣數量可能下降；若有確定需求，可考慮今天先完成換匯。",
        STRATEGY_WAIT: "模型預測未來可兌換的外幣數量可能上升；設定較有利的目標匯率，未達標則於期限末執行。",
        STRATEGY_SPLIT: "目前方向訊號不足以支持單一時點決策，分散換匯日期以降低集中在單一匯率時點的風險。",
    }

    stats = backtest["strategies"][selected]
    current_rate = forecast["current_rate"] if forecast else None
    target_rate = (
        current_rate * (1 + target_pct / 100)
        if current_rate is not None else None
    )

    target_rate_note = None
    if selected == STRATEGY_WAIT and forecast and target_rate is not None:
        if forecast["predicted_rate"] < target_rate:
            target_rate_note = (
                "目標門檻高於回歸模型預測值，達標並不確定；若未達標，仍須於期限末執行換匯。"
            )
        else:
            target_rate_note = (
                "回歸模型預測值高於目標門檻，但不代表期間內一定會觸及目標匯率。"
            )

    return {
        "strategy_key": selected,
        "strategy_label": labels[selected],
        "strategy_description": descriptions[selected],
        "signal_accepted": bool(signal_accepted),
        "signal_direction": predicted_direction,
        "signal_confidence": float(confidence),
        "direction_probabilities": probabilities,
        "classifier_name": classifier_name,
        "classifier_beats_baseline": bool(classifier_beats_baseline),
        "cv_balanced_accuracy": cv_balanced_accuracy,
        "baseline_cv_balanced_accuracy": baseline_balanced_accuracy,
        "cv_improvement_pp": improvement_pp,
        "regression_direction": regression_direction,
        "regression_change_pct": regression_change,
        "model_status": "方向訊號通過" if signal_accepted else "方向訊號未通過",
        "reason": " ".join(reasons),
        "risk_profile": risk_profile,
        "thresholds": thresholds,
        "target_rate": target_rate if selected == STRATEGY_WAIT else None,
        "target_rate_note": target_rate_note,
        "execution_plan": _execution_plan(
            selected, amount_twd, horizon_days, risk_profile
        ),
        "historical_average_received": stats["average_received"],
        "historical_difference_vs_immediate_pct": stats["avg_difference_pct_vs_immediate"],
        "risk_warning": (
            "此建議依模型與歷史資料產生，不保證未來匯率。若有確定付款日期，應優先確保期限前取得足夠外幣；"
            "等待策略若未達目標，須按預定期限執行。"
        ),
    }
