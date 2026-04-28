from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelResult:
    coefficients: pd.Series
    predictions: pd.Series
    actuals: pd.Series
    metrics: dict[str, float]
    frame: pd.DataFrame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["log_fx"] = np.log(data["fx_rate"])
    data["fx_return"] = data["log_fx"].diff()
    data["fx_return_next"] = data["fx_return"].shift(-1)
    data["spread"] = data["domestic_rate"] - data["us_rate"]
    data["spread_change"] = data["spread"].diff()
    data["fx_return_lag1"] = data["fx_return"].shift(1)
    data["spread_lag1"] = data["spread"].shift(1)
    data = data.dropna()
    return data


def fit_linear_model(frame: pd.DataFrame, train_ratio: float = 0.8) -> ModelResult:
    data = build_features(frame)
    feature_columns = ["spread_lag1", "fx_return_lag1", "spread_change"]
    target_column = "fx_return_next"
    ridge_penalty = 1e-6

    split_index = max(1, int(len(data) * train_ratio))
    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()

    train_matrix = np.column_stack([np.ones(len(train), dtype=float)] + [train[column].to_numpy(dtype=float) for column in feature_columns])
    test_matrix = np.column_stack([np.ones(len(test), dtype=float)] + [test[column].to_numpy(dtype=float) for column in feature_columns])

    target = train[target_column].to_numpy(dtype=float)
    regularizer = ridge_penalty * np.eye(train_matrix.shape[1])
    regularizer[0, 0] = 0.0
    beta = np.linalg.solve(train_matrix.T @ train_matrix + regularizer, train_matrix.T @ target)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        prediction_values = test_matrix @ beta if len(test) else np.array([])
    predictions = pd.Series(prediction_values, index=test.index, name="prediction")
    actuals = test[target_column].rename("actual")

    error = actuals - predictions
    metrics = {
        "rmse": float(np.sqrt(np.mean(np.square(error)))) if len(error) else float("nan"),
        "mae": float(np.mean(np.abs(error))) if len(error) else float("nan"),
        "directional_accuracy": float(np.mean(np.sign(predictions) == np.sign(actuals))) if len(error) else float("nan"),
        "observations": float(len(test)),
    }

    coefficients = pd.Series(beta, index=["intercept", *feature_columns], name="coefficient")
    result_frame = test.assign(prediction=predictions, actual=actuals)
    return ModelResult(
        coefficients=coefficients,
        predictions=predictions,
        actuals=actuals,
        metrics=metrics,
        frame=result_frame,
    )


def forecast_next_period(frame: pd.DataFrame, coefficients: pd.Series) -> float:
    data = build_features(frame)
    latest = data.iloc[-1]
    features = np.array([
        1.0,
        float(latest["spread_lag1"]),
        float(latest["fx_return_lag1"]),
        float(latest["spread_change"]),
    ])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return float(features @ coefficients.to_numpy())
