import argparse
import os
import pickle
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FEATURE_COLS = [
    "month", "week", "day_of_week", "quarter", "is_q4", "is_nov_dec",
    "spend", "clicks", "impressions", "daily_budget",
    "cpc", "cvr", "aov",
    "channel_enc", "campaign_type_enc",
]
TARGET_COLS = ["revenue", "roas"]


def load_features(features_path):
    return pd.read_parquet(features_path)


def prepare_dataset(df):
    df = df.copy()
    df = df[df["spend"] > 0].copy()
    cat_cols = ["channel", "campaign_type"]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df[["channel_enc", "campaign_type_enc"]] = enc.fit_transform(df[cat_cols].astype(str))
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    df[TARGET_COLS] = df[TARGET_COLS].fillna(0)
    X = df[FEATURE_COLS]
    y = df[TARGET_COLS]
    return X, y, enc


def train(X, y):
    base = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=SEED,
    )
    model = MultiOutputRegressor(base, n_jobs=-1)
    model.fit(X, y)
    return model


def main(data_dir, model_out, features_path="features.parquet"):
    if not os.path.exists(features_path):
        print("[INFO] Generating features from training data ...")
        import sys
        import importlib.util
        sys.argv = ["generate_features.py", "--data-dir", data_dir, "--out", features_path]
        spec = importlib.util.spec_from_file_location(
            "generate_features", os.path.join(os.path.dirname(__file__), "generate_features.py")
        )
        gf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gf)
        gf.main(data_dir, features_path)

    print("[INFO] Loading features ...")
    df = load_features(features_path)
    print(f"       {len(df):,} rows loaded")

    print("[INFO] Preparing dataset ...")
    X, y, cat_encoder = prepare_dataset(df)
    print(f"       Training on {len(X):,} samples, {len(FEATURE_COLS)} features")

    print("[INFO] Training model ...")
    model = train(X, y)

    y_pred = model.predict(X)
    residuals = y.values - y_pred
    residual_std = residuals.std(axis=0)

    bundle = {
        "model": model,
        "cat_encoder": cat_encoder,
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "residual_std": residual_std,
        "channels": df["channel"].unique().tolist(),
        "campaign_types": df["campaign_type"].unique().tolist(),
        "campaign_names": df["campaign_name"].unique().tolist(),
        "data_date_range": {
            "min": str(df["date"].min().date()),
            "max": str(df["date"].max().date()),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(bundle, f)

    print(f"[INFO] Model saved -> {model_out}")
    print(f"       Revenue residual std: ${residual_std[0]:,.2f}")
    print(f"       ROAS   residual std: {residual_std[1]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the forecasting model")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--model-out", default="./pickle/model.pkl")
    args = parser.parse_args()
    main(args.data_dir, args.model_out)
