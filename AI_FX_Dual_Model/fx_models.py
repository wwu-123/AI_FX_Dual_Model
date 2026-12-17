from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DIRECTION_CLASSES = ["下降", "持平", "上升"]
DIRECTION_DEADBAND_PCT = 0.05  # Project rule: changes within +/-0.05% are labelled flat.


def make_features(series: pd.Series) -> pd.DataFrame:
    """Build features using only data known at each forecast origin."""
    s = series.astype(float).sort_index()
    returns = s.pct_change()
    x = pd.DataFrame(index=s.index)
    x["spot"] = s

    for lag in [1, 2, 3, 5, 10, 20]:
        x[f"rate_lag_{lag}"] = s.shift(lag)
        x[f"return_{lag}"] = s.pct_change(lag)

    for window in [5, 10, 20]:
        x[f"sma_gap_{window}"] = s / s.rolling(window).mean() - 1
        x[f"volatility_{window}"] = returns.rolling(window).std()
        x[f"momentum_{window}"] = s / s.shift(window) - 1

    delta = s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi_14"] = 100 - (100 / (1 + rs))
    x["ema_gap_12"] = s / s.ewm(span=12, adjust=False).mean() - 1
    x["ema_gap_26"] = s / s.ewm(span=26, adjust=False).mean() - 1

    return x.replace([np.inf, -np.inf], np.nan)


def build_regressors():
    return {
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=220,
            max_depth=6,
            min_samples_leaf=4,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.05,
            max_leaf_nodes=12,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def build_classifiers():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=260,
            max_depth=7,
            min_samples_leaf=5,
            max_features=0.8,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }


def make_direction_labels(origin_rate: pd.Series, future_rate: pd.Series) -> pd.Series:
    """
    Label the future TWD purchasing power in foreign currency:
    positive = 1 TWD can buy more foreign currency; negative = less.
    Flat band is a project-defined +/-0.05% of origin quote.
    """
    pct_change = (future_rate / origin_rate - 1) * 100
    labels = np.where(
        pct_change > DIRECTION_DEADBAND_PCT,
        "上升",
        np.where(pct_change < -DIRECTION_DEADBAND_PCT, "下降", "持平"),
    )
    return pd.Series(labels, index=origin_rate.index, name="direction")


def _safe_balanced_accuracy(y_true, y_pred):
    if len(y_true) == 0:
        return None
    return float(balanced_accuracy_score(y_true, y_pred))


def _classifier_metrics(y_true, y_pred):
    unique_true = set(pd.Series(y_true).astype(str).tolist())
    balanced_acc = (
        _safe_balanced_accuracy(y_true, y_pred)
        if len(unique_true) >= 2 else None
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced_acc,
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=DIRECTION_CLASSES,
                average="macro",
                zero_division=0,
            )
        ),
    }


def _align_probabilities(model, X, classes=DIRECTION_CLASSES):
    raw = model.predict_proba(X)[0]
    model_classes = list(model.classes_)
    result = {name: 0.0 for name in classes}
    for label, probability in zip(model_classes, raw):
        result[str(label)] = float(probability)
    total = sum(result.values())
    if total > 0:
        result = {key: value / total for key, value in result.items()}
    return result


def train_and_forecast(series: pd.Series, currency: str, horizon: int = 5) -> dict:
    """
    Dual-model pipeline:
    A) Regression forecasts a future exchange-rate quote.
    B) Classification estimates down/flat/up direction probabilities.

    Holdout and CV both include a horizon-sized gap to avoid training labels
    crossing into validation/test periods.
    """
    if horizon not in (5, 20):
        raise ValueError("預測期間僅支援 5 或 20 個交易日。")
    if series is None or len(series) < 180:
        raise ValueError("歷史匯率至少需要 180 筆有效觀測值，建議同步近 3～5 年資料。")

    s = series.astype(float).sort_index()
    features = make_features(s)
    future_rate = s.shift(-horizon).rename("future_rate")
    origin_rate = s.rename("origin_rate")
    direction = make_direction_labels(origin_rate, future_rate)

    data = pd.concat(
        [features, future_rate, origin_rate, direction],
        axis=1,
    ).dropna()

    if len(data) < 130:
        raise ValueError("特徵處理後有效資料不足，請同步更長期間的歷史匯率。")

    feature_cols = list(features.columns)
    X = data[feature_cols]
    y_reg = data["future_rate"]
    origin = data["origin_rate"]
    y_dir = data["direction"]

    # Chronological holdout with horizon-sized embargo gap.
    split_at = int(len(data) * 0.80)
    split_at = min(max(split_at, 90), len(data) - 35)
    train_end = split_at - horizon
    if train_end < 60 or len(data) - split_at < 25:
        raise ValueError("訓練或測試樣本不足，請同步更長期間的歷史匯率。")

    X_train = X.iloc[:train_end]
    X_test = X.iloc[split_at:]
    y_reg_train, y_reg_test = y_reg.iloc[:train_end], y_reg.iloc[split_at:]
    y_dir_train, y_dir_test = y_dir.iloc[:train_end], y_dir.iloc[split_at:]
    origin_test = origin.iloc[split_at:]

    # -------- Regression models --------
    regression_scores = {
        "Naive Baseline": {
            "holdout_mae": float(mean_absolute_error(y_reg_test, origin_test)),
            "holdout_rmse": float(np.sqrt(mean_squared_error(y_reg_test, origin_test))),
        }
    }
    for name, model in build_regressors().items():
        model.fit(X_train, y_reg_train)
        pred = model.predict(X_test)
        regression_scores[name] = {
            "holdout_mae": float(mean_absolute_error(y_reg_test, pred)),
            "holdout_rmse": float(np.sqrt(mean_squared_error(y_reg_test, pred))),
        }

    regression_cv_errors = {name: [] for name in regression_scores}

    # -------- Classification models --------
    classification_holdout = {}
    for name, model in build_classifiers().items():
        if y_dir_train.nunique() < 2:
            classification_holdout[name] = {
                "accuracy": None,
                "balanced_accuracy": None,
                "macro_f1": None,
                "note": "訓練資料只有單一方向類別，無法建立分類模型。",
            }
            continue
        model.fit(X_train, y_dir_train)
        pred = model.predict(X_test)
        classification_holdout[name] = _classifier_metrics(y_dir_test, pred)

    # Majority-class baseline is learned only from each training fold.
    cv_reg_abs_errors = {name: [] for name in regression_scores}
    cv_cls_true = {name: [] for name in ["Majority Baseline", *build_classifiers().keys()]}
    cv_cls_pred = {name: [] for name in cv_cls_true}

    splitter = TimeSeriesSplit(n_splits=4, gap=horizon)
    for train_idx, test_idx in splitter.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_reg_tr, y_reg_te = y_reg.iloc[train_idx], y_reg.iloc[test_idx]
        origin_te = origin.iloc[test_idx]
        y_dir_tr, y_dir_te = y_dir.iloc[train_idx], y_dir.iloc[test_idx]

        baseline_reg = origin_te.to_numpy()
        cv_reg_abs_errors["Naive Baseline"].extend(
            np.abs(y_reg_te.to_numpy() - baseline_reg).tolist()
        )
        for name, model in build_regressors().items():
            model.fit(X_tr, y_reg_tr)
            pred = model.predict(X_te)
            cv_reg_abs_errors[name].extend(
                np.abs(y_reg_te.to_numpy() - pred).tolist()
            )

        majority_class = y_dir_tr.mode().iloc[0]
        majority_pred = np.repeat(majority_class, len(y_dir_te))
        cv_cls_true["Majority Baseline"].extend(y_dir_te.tolist())
        cv_cls_pred["Majority Baseline"].extend(majority_pred.tolist())

        for name, model in build_classifiers().items():
            if y_dir_tr.nunique() < 2:
                pred = np.repeat(majority_class, len(y_dir_te))
            else:
                model.fit(X_tr, y_dir_tr)
                pred = model.predict(X_te)
            cv_cls_true[name].extend(y_dir_te.tolist())
            cv_cls_pred[name].extend(pred.tolist())

    for name in regression_scores:
        regression_scores[name]["cv_mae"] = float(
            np.mean(cv_reg_abs_errors[name])
        )

    classification_scores = {}
    for name in cv_cls_true:
        metrics = _classifier_metrics(cv_cls_true[name], cv_cls_pred[name])
        classification_scores[name] = metrics

    best_regression = min(
        regression_scores,
        key=lambda name: regression_scores[name]["cv_mae"],
    )
    best_classifier_candidates = [
        name for name in build_classifiers()
        if classification_scores[name]["balanced_accuracy"] is not None
    ]
    if best_classifier_candidates:
        best_classifier = max(
            best_classifier_candidates,
            key=lambda name: classification_scores[name]["balanced_accuracy"],
        )
    else:
        best_classifier = "Majority Baseline"

    baseline_reg_cv = regression_scores["Naive Baseline"]["cv_mae"]
    best_reg_cv = regression_scores[best_regression]["cv_mae"]
    reg_improvement_pct = (
        (baseline_reg_cv - best_reg_cv) / baseline_reg_cv * 100
        if baseline_reg_cv > 0 else 0.0
    )
    reg_beats_baseline = (
        best_regression != "Naive Baseline" and best_reg_cv < baseline_reg_cv
    )

    baseline_cls_metrics = classification_scores["Majority Baseline"]
    if best_classifier == "Majority Baseline":
        chosen_cls_metrics = baseline_cls_metrics
    else:
        chosen_cls_metrics = classification_scores[best_classifier]
    cls_improvement_pp = (
        (chosen_cls_metrics["balanced_accuracy"] - baseline_cls_metrics["balanced_accuracy"]) * 100
        if chosen_cls_metrics["balanced_accuracy"] is not None
        and baseline_cls_metrics["balanced_accuracy"] is not None
        else 0.0
    )
    classifier_beats_baseline = (
        best_classifier != "Majority Baseline" and cls_improvement_pp > 0
    )

    # -------- Forecast next horizon from latest feature row --------
    latest_features = features.dropna().iloc[[-1]][feature_cols]
    current_rate = float(s.iloc[-1])

    regression_forecasts = {"Naive Baseline": current_rate}
    for name, model in build_regressors().items():
        model.fit(X[feature_cols], y_reg)
        regression_forecasts[name] = float(model.predict(latest_features)[0])

    predicted_rate = max(float(regression_forecasts[best_regression]), 1e-12)
    predicted_change_pct = (predicted_rate / current_rate - 1) * 100
    regression_holdout_mae = regression_scores[best_regression]["holdout_mae"]
    prediction_error_pct = (
        regression_holdout_mae / current_rate * 100 if current_rate else 0.0
    )
    if abs(predicted_change_pct) < prediction_error_pct:
        regression_direction = "不明確"
    elif predicted_change_pct > 0:
        regression_direction = "上升"
    else:
        regression_direction = "下降"

    classifier_probabilities = {label: 0.0 for label in DIRECTION_CLASSES}
    classifier_prediction = "持平"
    classifier_confidence = 1.0
    classifier_model_name = best_classifier

    if y_dir.nunique() < 2:
        # The full labelled sample contains only one class; no directional
        # classifier can be validly fitted, even if some earlier CV folds had
        # more than one class.
        only_class = str(y_dir.iloc[-1])
        classifier_probabilities = {label: (1.0 if label == only_class else 0.0)
                                     for label in DIRECTION_CLASSES}
        classifier_prediction = only_class
        classifier_confidence = 1.0
        classifier_model_name = "無法訓練（資料僅含單一方向類別）"
        classifier_beats_baseline = False
    elif best_classifier != "Majority Baseline":
        final_classifier = build_classifiers()[best_classifier]
        final_classifier.fit(X[feature_cols], y_dir)
        classifier_probabilities = _align_probabilities(
            final_classifier, latest_features
        )
        classifier_prediction = max(
            classifier_probabilities,
            key=classifier_probabilities.get,
        )
        classifier_confidence = classifier_probabilities[classifier_prediction]
    else:
        # No valid classifier was learned; return neutral probabilities explicitly.
        classifier_probabilities = {"下降": 0.0, "持平": 1.0, "上升": 0.0}
        classifier_prediction = "持平"
        classifier_confidence = 1.0

    classification = {
        "best_model": classifier_model_name,
        "prediction": classifier_prediction,
        "confidence": float(classifier_confidence),
        "probabilities": classifier_probabilities,
        "cv_accuracy": chosen_cls_metrics["accuracy"],
        "cv_balanced_accuracy": chosen_cls_metrics["balanced_accuracy"],
        "cv_macro_f1": chosen_cls_metrics["macro_f1"],
        "baseline_cv_balanced_accuracy": baseline_cls_metrics["balanced_accuracy"],
        "cv_improvement_pp": float(cls_improvement_pp),
        "beats_baseline": bool(classifier_beats_baseline),
        "model_status": "優於方向基準" if classifier_beats_baseline else "未優於方向基準",
        "direction_deadband_pct": DIRECTION_DEADBAND_PCT,
        "class_distribution_pct": {
            str(k): float(v * 100)
            for k, v in y_dir.value_counts(normalize=True).to_dict().items()
        },
        "probability_note": "分類模型 predict_proba 輸出為模型估計分數，尚未經機率校準，不應直接解讀為真實事件發生機率。",
        "holdout": classification_holdout,
    }

    return {
        "currency": currency,
        "base_currency": "TWD",
        "quote_convention": f"1 TWD = x {currency}",
        "latest_date": s.index[-1].strftime("%Y-%m-%d"),
        "current_rate": current_rate,
        "predicted_rate": predicted_rate,
        "predicted_change_pct": float(predicted_change_pct),
        "prediction_error_pct": float(prediction_error_pct),
        "prediction_lower": max(predicted_rate - regression_holdout_mae, 1e-12),
        "prediction_upper": predicted_rate + regression_holdout_mae,
        "best_model": best_regression,
        "best_holdout_mae": float(regression_holdout_mae),
        "best_cv_mae": float(best_reg_cv),
        "baseline_cv_mae": float(baseline_reg_cv),
        "cv_improvement_pct": float(reg_improvement_pct),
        "model_beats_baseline": bool(reg_beats_baseline),
        "model_status": "優於基準" if reg_beats_baseline else "未優於基準",
        "regression_direction": regression_direction,
        "regression_scores": regression_scores,
        "scores": regression_scores,
        "classification": classification,
        "horizon_trading_days": horizon,
        "training_observations": int(len(X_train)),
        "test_observations": int(len(X_test)),
        "feature_count": int(len(feature_cols)),
        "prediction_meaning": f"預測約 {horizon} 個匯率觀測日後的參考匯率；非日曆日保證。",
        "validation_method": f"時間順序 Holdout + TimeSeriesSplit；兩者均排除 {horizon} 筆預測間隔。",
    }
