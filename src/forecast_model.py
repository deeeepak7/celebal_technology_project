"""
Forecasting model: predicts next-half-hour energy_kwh per household.

Uses a single global LightGBM model across all households (household
identity is captured via the Acorn/tariff categorical features + each
household's own lag/rolling features) — this scales to thousands of
meters without training one model per meter.

Split strategy: time-based (train on the past, test on the most recent
period) — never a random split, which would leak future info into training.
"""
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

import config as cfg
from features import FEATURE_COLUMNS


def time_based_split(df: pd.DataFrame, test_frac: float = 0.15):
    cutoff = df["timestamp"].quantile(1 - test_frac)
    train = df[df["timestamp"] < cutoff]
    test = df[df["timestamp"] >= cutoff]
    return train, test


def train_forecaster(feat_df: pd.DataFrame):
    df = feat_df.dropna(subset=["energy_kwh"]).copy()
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    df = df.dropna(subset=[c for c in cols if not str(df[c].dtype) == "category"])

    train, test = time_based_split(df)

    cat_cols = [c for c in ["stdorToU", "Acorn", "Acorn_grouped"] if c in cols]
    model = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg.RANDOM_STATE,
    )
    model.fit(
        train[cols], train["energy_kwh"],
        categorical_feature=cat_cols,
        eval_set=[(test[cols], test["energy_kwh"])],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
    )

    preds = model.predict(test[cols])
    mae = mean_absolute_error(test["energy_kwh"], preds)
    rmse = np.sqrt(mean_squared_error(test["energy_kwh"], preds))
    print(f"Test MAE:  {mae:.4f} kWh")
    print(f"Test RMSE: {rmse:.4f} kWh")

    test = test.copy()
    test["predicted_kwh"] = preds
    test["residual"] = test["energy_kwh"] - test["predicted_kwh"]

    return model, cols, test, {"mae": mae, "rmse": rmse}


if __name__ == "__main__":
    feat = pd.read_parquet(cfg.OUTPUTS_DIR / "features.parquet")
    model, cols, test_with_preds, metrics = train_forecaster(feat)

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_cols": cols}, cfg.MODELS_DIR / "forecaster.joblib")

    test_with_preds.to_parquet(cfg.OUTPUTS_DIR / "test_predictions.parquet", index=False)
    print("Model saved to models/forecaster.joblib")
    print("Predictions saved to outputs/test_predictions.parquet")
    print("Top feature importances:")
    imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    print(imp.head(10))
