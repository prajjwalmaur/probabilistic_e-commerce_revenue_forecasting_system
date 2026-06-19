import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

GOOGLE_ADS_COLS = {
    "date_col": "segments_date",
    "spend_col": "metrics_cost_micros",
    "revenue_col": "metrics_conversions_value",
    "conversions_col": "metrics_conversions",
    "clicks_col": "metrics_clicks",
    "impressions_col": "metrics_impressions",
    "campaign_name_col": "campaign_name",
    "campaign_type_col": "campaign_advertising_channel_type",
    "budget_col": "campaign_budget_amount",
    "spend_scale": 1e6,
    "channel": "google_ads",
}

META_ADS_COLS = {
    "date_col": "date_start",
    "spend_col": "spend",
    "revenue_col": "conversion",
    "conversions_col": "conversion",
    "clicks_col": "clicks",
    "impressions_col": "impressions",
    "campaign_name_col": "campaign_name",
    "campaign_type_col": None,
    "budget_col": "daily_budget",
    "spend_scale": 1.0,
    "channel": "meta_ads",
}

BING_ADS_COLS = {
    "date_col": "TimePeriod",
    "spend_col": "Spend",
    "revenue_col": "Revenue",
    "conversions_col": "Conversions",
    "clicks_col": "Clicks",
    "impressions_col": "Impressions",
    "campaign_name_col": "CampaignName",
    "campaign_type_col": "CampaignType",
    "budget_col": "DailyBudget",
    "spend_scale": 1.0,
    "channel": "ms_ads",
}

FILE_MAPPINGS = {
    "google_ads": GOOGLE_ADS_COLS,
    "meta_ads": META_ADS_COLS,
    "bing": BING_ADS_COLS,
}


def detect_file_type(filename):
    fn = os.path.basename(filename).lower()
    if "google" in fn:
        return "google_ads"
    if "meta" in fn or "facebook" in fn:
        return "meta_ads"
    if "bing" in fn or "microsoft" in fn or "ms_ads" in fn:
        return "bing"
    return None


def load_channel_csv(filepath, cfg):
    df = pd.read_csv(filepath, low_memory=False)
    df["date"] = pd.to_datetime(df[cfg["date_col"]], errors="coerce")
    df = df.dropna(subset=["date"])
    df["spend"] = pd.to_numeric(df[cfg["spend_col"]], errors="coerce").fillna(0)
    df["spend"] = df["spend"] / cfg["spend_scale"]
    df["revenue"] = pd.to_numeric(df[cfg["revenue_col"]], errors="coerce").fillna(0)
    df["conversions"] = pd.to_numeric(df[cfg["conversions_col"]], errors="coerce").fillna(0)
    df["clicks"] = pd.to_numeric(df[cfg["clicks_col"]], errors="coerce").fillna(0)
    df["impressions"] = pd.to_numeric(df[cfg["impressions_col"]], errors="coerce").fillna(0)
    df["campaign_name"] = df[cfg["campaign_name_col"]].astype(str).str.strip()
    if cfg["campaign_type_col"] and cfg["campaign_type_col"] in df.columns:
        df["campaign_type"] = df[cfg["campaign_type_col"]].astype(str).str.strip()
    else:
        df["campaign_type"] = "Unknown"
    if cfg["budget_col"] and cfg["budget_col"] in df.columns:
        df["daily_budget"] = pd.to_numeric(df[cfg["budget_col"]], errors="coerce").fillna(0)
    else:
        df["daily_budget"] = 0.0
    df["channel"] = cfg["channel"]
    return df[["date", "channel", "campaign_name", "campaign_type",
               "spend", "revenue", "conversions", "clicks", "impressions", "daily_budget"]]


def add_time_features(df):
    df = df.sort_values("date").copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["quarter"] = df["date"].dt.quarter
    df["is_q4"] = (df["quarter"] == 4).astype(int)
    df["is_nov_dec"] = (df["month"].isin([11, 12])).astype(int)
    df["roas"] = np.where(df["spend"] > 0, df["revenue"] / df["spend"], 0.0)
    df["cpc"] = np.where(df["clicks"] > 0, df["spend"] / df["clicks"], 0.0)
    df["cvr"] = np.where(df["clicks"] > 0, df["conversions"] / df["clicks"], 0.0)
    df["aov"] = np.where(df["conversions"] > 0, df["revenue"] / df["conversions"], 0.0)
    return df


def aggregate_weekly(df):
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="d")
    grp = df.groupby(["week_start", "channel", "campaign_name", "campaign_type"], as_index=False).agg(
        spend=("spend", "sum"),
        revenue=("revenue", "sum"),
        conversions=("conversions", "sum"),
        clicks=("clicks", "sum"),
        impressions=("impressions", "sum"),
        daily_budget=("daily_budget", "mean"),
    )
    grp = grp.rename(columns={"week_start": "date"})
    grp = add_time_features(grp)
    return grp


def build_channel_summary(df):
    grp = df.groupby(["date", "channel"], as_index=False).agg(
        spend=("spend", "sum"),
        revenue=("revenue", "sum"),
        conversions=("conversions", "sum"),
        clicks=("clicks", "sum"),
        impressions=("impressions", "sum"),
    )
    grp = add_time_features(grp)
    return grp


def main(data_dir, out_path):
    all_frames = []
    csv_files = [f for f in os.listdir(data_dir) if f.lower().endswith(".csv")]
    if not csv_files:
        print(f"[ERROR] No CSV files found in {data_dir}", file=sys.stderr)
        sys.exit(1)
    for fname in csv_files:
        ftype = detect_file_type(fname)
        if ftype is None:
            print(f"[WARN] Could not detect channel for {fname}; skipping.")
            continue
        fpath = os.path.join(data_dir, fname)
        print(f"[INFO] Loading {fname} as {ftype} ...")
        try:
            chunk = load_channel_csv(fpath, FILE_MAPPINGS[ftype])
            all_frames.append(chunk)
            print(f"       -> {len(chunk):,} rows loaded")
        except Exception as exc:
            print(f"[WARN] Failed to load {fname}: {exc}")
    if not all_frames:
        print("[ERROR] No data loaded.", file=sys.stderr)
        sys.exit(1)
    raw = pd.concat(all_frames, ignore_index=True)
    print(f"[INFO] Total raw rows: {len(raw):,}")
    weekly_campaign = aggregate_weekly(raw)
    weekly_channel = build_channel_summary(
        raw.assign(week_start=raw["date"] - pd.to_timedelta(raw["date"].dt.dayofweek, unit="d"))
    )
    weekly_channel = weekly_channel.copy()
    weekly_campaign["level"] = "campaign"
    weekly_channel["level"] = "channel"
    weekly_channel["campaign_name"] = "__ALL__"
    weekly_channel["campaign_type"] = "__ALL__"
    combined = pd.concat([weekly_campaign, weekly_channel], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True) if os.path.dirname(out_path) else None
    combined.to_parquet(out_path, index=False)
    print(f"[INFO] Features saved -> {out_path}  ({len(combined):,} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate features from marketing CSVs")
    parser.add_argument("--data-dir", default="./data", help="Folder with input CSVs")
    parser.add_argument("--out", default="features.parquet", help="Output parquet path")
    args = parser.parse_args()
    main(args.data_dir, args.out)
