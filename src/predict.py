import argparse
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

MONTHLY_SEASONALITY = {
    1: 0.80, 2: 0.82, 3: 0.90, 4: 0.88,
    5: 0.92, 6: 0.95, 7: 0.97, 8: 0.96,
    9: 0.98, 10: 1.05, 11: 1.35, 12: 1.25,
}

BUDGET_ELASTICITY = 0.7


def load_model(model_path):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_features(features_path):
    return pd.read_parquet(features_path)


def get_latest_period(df, level="campaign"):
    sub = df[df["level"] == level].copy()
    sub = sub.sort_values("date")
    last_date = sub["date"].max()
    cutoff = last_date - pd.Timedelta(weeks=4)
    recent = sub[sub["date"] >= cutoff]
    grp_cols = ["channel", "campaign_name", "campaign_type"]
    agg = recent.groupby(grp_cols, as_index=False).agg(
        spend=("spend", "mean"),
        revenue=("revenue", "mean"),
        conversions=("conversions", "mean"),
        clicks=("clicks", "mean"),
        impressions=("impressions", "mean"),
        daily_budget=("daily_budget", "mean"),
        month=("month", "last"),
        week=("week", "last"),
        day_of_week=("day_of_week", "last"),
        quarter=("quarter", "last"),
        is_q4=("is_q4", "last"),
        is_nov_dec=("is_nov_dec", "last"),
        cpc=("cpc", "mean"),
        cvr=("cvr", "mean"),
        aov=("aov", "mean"),
    )
    return agg


def apply_seasonality(value, from_month, to_month):
    src = MONTHLY_SEASONALITY.get(from_month, 1.0)
    tgt = MONTHLY_SEASONALITY.get(to_month, 1.0)
    return value * (tgt / src)


def forecast_horizon(baseline_df, bundle, horizon_days, budget_override=None):
    model = bundle["model"]
    cat_enc = bundle["cat_encoder"]
    feature_cols = bundle["feature_cols"]
    residual_std = bundle["residual_std"]

    horizon_weeks = max(1, horizon_days // 7)
    from_date = pd.Timestamp.today().normalize()
    results = []

    for _, row in baseline_df.iterrows():
        channel = row["channel"]
        camp_name = row["campaign_name"]
        camp_type = row["campaign_type"]

        budget_mult = 1.0
        if budget_override and channel in budget_override:
            budget_mult = budget_override[channel]

        weekly_spend = row["spend"] * budget_mult
        total_revenue_samples = []

        for w in range(horizon_weeks):
            target_date = from_date + pd.Timedelta(weeks=w)
            tgt_month = target_date.month

            s_spend = apply_seasonality(weekly_spend, int(row["month"]), tgt_month)
            s_clicks = apply_seasonality(row["clicks"], int(row["month"]), tgt_month)

            feat = {
                "month": tgt_month,
                "week": target_date.isocalendar()[1],
                "day_of_week": 0,
                "quarter": (tgt_month - 1) // 3 + 1,
                "is_q4": 1 if (tgt_month - 1) // 3 + 1 == 4 else 0,
                "is_nov_dec": 1 if tgt_month in (11, 12) else 0,
                "spend": s_spend,
                "clicks": s_clicks,
                "impressions": apply_seasonality(row["impressions"], int(row["month"]), tgt_month),
                "daily_budget": row["daily_budget"] * budget_mult,
                "cpc": row["cpc"],
                "cvr": row["cvr"],
                "aov": row["aov"],
            }

            cat_in = pd.DataFrame([[channel, camp_type]], columns=["channel", "campaign_type"])
            enc_vals = cat_enc.transform(cat_in.astype(str))
            feat["channel_enc"] = enc_vals[0, 0]
            feat["campaign_type_enc"] = enc_vals[0, 1]

            X = pd.DataFrame([feat])[feature_cols]
            pred = model.predict(X)[0]

            pred_rev = max(0, pred[0])
            pred_roas = max(0, pred[1])

            n_samples = 500
            rev_samples = pred_rev + np.random.normal(0, residual_std[0], n_samples)
            roas_samples = pred_roas + np.random.normal(0, residual_std[1], n_samples)
            rev_samples = np.clip(rev_samples, 0, None)
            roas_samples = np.clip(roas_samples, 0, None)

            total_revenue_samples.append(rev_samples)

        total_rev_samples = np.sum(total_revenue_samples, axis=0)
        mean_rev = float(np.mean(total_rev_samples))
        p10_rev = float(np.percentile(total_rev_samples, 10))
        p90_rev = float(np.percentile(total_rev_samples, 90))

        total_spend = weekly_spend * horizon_weeks
        mean_roas = mean_rev / total_spend if total_spend > 0 else 0.0
        p10_roas = p10_rev / total_spend if total_spend > 0 else 0.0
        p90_roas = p90_rev / total_spend if total_spend > 0 else 0.0

        results.append({
            "forecast_horizon_days": horizon_days,
            "channel": channel,
            "campaign_name": camp_name,
            "campaign_type": camp_type,
            "projected_spend": round(total_spend, 2),
            "revenue_p10": round(p10_rev, 2),
            "revenue_mean": round(mean_rev, 2),
            "revenue_p90": round(p90_rev, 2),
            "roas_p10": round(p10_roas, 4),
            "roas_mean": round(mean_roas, 4),
            "roas_p90": round(p90_roas, 4),
        })

    return pd.DataFrame(results)


def generate_channel_summary(df):
    grp = df.groupby(["forecast_horizon_days", "channel"], as_index=False).agg(
        projected_spend=("projected_spend", "sum"),
        revenue_p10=("revenue_p10", "sum"),
        revenue_mean=("revenue_mean", "sum"),
        revenue_p90=("revenue_p90", "sum"),
    )
    grp["roas_p10"] = (grp["revenue_p10"] / grp["projected_spend"]).round(4)
    grp["roas_mean"] = (grp["revenue_mean"] / grp["projected_spend"]).round(4)
    grp["roas_p90"] = (grp["revenue_p90"] / grp["projected_spend"]).round(4)
    grp["campaign_name"] = "__CHANNEL_TOTAL__"
    grp["campaign_type"] = "__ALL__"
    return grp


def generate_overall_summary(df):
    grp = df.groupby(["forecast_horizon_days"], as_index=False).agg(
        projected_spend=("projected_spend", "sum"),
        revenue_p10=("revenue_p10", "sum"),
        revenue_mean=("revenue_mean", "sum"),
        revenue_p90=("revenue_p90", "sum"),
    )
    grp["roas_p10"] = (grp["revenue_p10"] / grp["projected_spend"]).round(4)
    grp["roas_mean"] = (grp["revenue_mean"] / grp["projected_spend"]).round(4)
    grp["roas_p90"] = (grp["revenue_p90"] / grp["projected_spend"]).round(4)
    grp["channel"] = "__ALL_CHANNELS__"
    grp["campaign_name"] = "__TOTAL__"
    grp["campaign_type"] = "__ALL__"
    return grp


def causal_summary(row):
    ch = row["channel"]
    horizon = int(row["forecast_horizon_days"])
    rev_mean = row["revenue_mean"]
    roas_mean = row["roas_mean"]
    rev_range = row["revenue_p90"] - row["revenue_p10"]
    uncertainty_pct = (rev_range / rev_mean * 100) if rev_mean > 0 else 0

    risk = "Low" if uncertainty_pct < 30 else ("Medium" if uncertainty_pct < 60 else "High")

    channel_labels = {
        "google_ads": "Google Ads",
        "meta_ads": "Meta Ads",
        "ms_ads": "Microsoft/Bing Ads",
        "__ALL_CHANNELS__": "All Channels (Blended)",
    }
    ch_label = channel_labels.get(ch, ch)

    narrative = (
        f"{ch_label} | {horizon}-Day Forecast: "
        f"Expected revenue ${rev_mean:,.0f} (P10: ${row['revenue_p10']:,.0f} - P90: ${row['revenue_p90']:,.0f}). "
        f"Blended ROAS {roas_mean:.2f}x (range {row['roas_p10']:.2f}x - {row['roas_p90']:.2f}x). "
        f"Forecast uncertainty: {risk} ({uncertainty_pct:.0f}% revenue spread). "
    )

    curr_month = pd.Timestamp.today().month
    if curr_month in (10, 11, 12):
        narrative += "Holiday seasonality is a key upside driver - Black Friday/Cyber Monday events typically generate 2-3x normal weekly revenue. "
    elif curr_month in (1, 2):
        narrative += "Post-holiday demand decline is expected; budget efficiency may improve as CPCs normalise. "
    else:
        narrative += "No major seasonal events expected in this window; performance should track historical baselines. "

    if roas_mean < 2.0:
        narrative += "ROAS is below the 2x threshold - consider reviewing campaign targeting and creative refresh. "
    elif roas_mean > 5.0:
        narrative += "Strong ROAS signals under-investment; incremental budget may deliver positive returns. "

    return narrative.strip()


def main(features_path, model_path, output_path, horizons):
    print(f"[INFO] Loading model from {model_path} ...")
    bundle = load_model(model_path)

    print(f"[INFO] Loading features from {features_path} ...")
    df = load_features(features_path)
    print(f"       {len(df):,} feature rows")

    baseline = get_latest_period(df, level="campaign")
    print(f"[INFO] Baseline campaigns: {len(baseline)}")

    all_results = []

    for h in horizons:
        print(f"[INFO] Forecasting {h}-day horizon ...")
        camp_fc = forecast_horizon(baseline, bundle, h)
        ch_fc = generate_channel_summary(camp_fc)
        overall_fc = generate_overall_summary(camp_fc[camp_fc["campaign_name"] != "__ALL__"])
        all_results.append(camp_fc)
        all_results.append(ch_fc)
        all_results.append(overall_fc)

    combined = pd.concat(all_results, ignore_index=True)

    mask = combined["campaign_name"].isin(["__CHANNEL_TOTAL__", "__TOTAL__"])
    combined["ai_causal_summary"] = ""
    combined.loc[mask, "ai_causal_summary"] = combined[mask].apply(causal_summary, axis=1)

    combined = combined.sort_values(
        ["forecast_horizon_days", "channel", "campaign_name"]
    ).reset_index(drop=True)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    combined.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n[INFO] Done! Predictions written to {output_path}")
    print(f"       Total rows: {len(combined):,}")

    print("\n== BLENDED FORECAST SUMMARY =====================")
    summary = combined[combined["campaign_name"] == "__TOTAL__"][
        ["forecast_horizon_days", "projected_spend", "revenue_p10", "revenue_mean",
         "revenue_p90", "roas_mean"]
    ]
    pd.set_option("display.float_format", "{:,.2f}".format)
    print(summary.to_string(index=False))
    print("=================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate probabilistic forecasts")
    parser.add_argument("--features", default="features.parquet")
    parser.add_argument("--model", default="./pickle/model.pkl")
    parser.add_argument("--output", default="./output/predictions.csv")
    parser.add_argument("--horizons", default="30,60,90")
    args = parser.parse_args()
    horizons = [int(h.strip()) for h in args.horizons.split(",")]
    main(args.features, args.model, args.output, horizons)
