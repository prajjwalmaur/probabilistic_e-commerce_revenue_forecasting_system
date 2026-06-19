# NetElixir — Probabilistic Revenue Forecasting

**Python version:** 3.12 (Anaconda distribution recommended)

## Quick Start

```bash
# Clone and set up
git clone <your-repo-url>
cd probabilistic_e-commerce_revenue_forecasting_system
pip install -r requirements.txt

./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

On Windows (PowerShell):
```powershell
bash run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

## Repository Structure

```
netelixir/
├── run.sh                    # Main pipeline entrypoint
├── requirements.txt          # Pinned Python dependencies
├── data/                     # Input CSVs (replaced at test time)
│   ├── google_ads_campaign_stats.csv
│   ├── meta_ads_campaign_stats.csv
│   └── bing_campaign_stats.csv
├── pickle/
│   └── model.pkl             # Pre-trained forecasting model
├── src/
│   ├── generate_features.py  # Ingests CSVs → features.parquet
│   ├── train_model.py        # Trains & saves the model (dev only)
│   └── predict.py            # Loads model → output/predictions.csv
├── output/
│   └── predictions.csv       # Generated forecasts
└── README.md
```

## Input Data Schema

The pipeline auto-detects channel files by filename pattern:

| File pattern | Channel | Key columns |
|---|---|---|
| `google*` | Google Ads | `segments_date`, `metrics_cost_micros`, `metrics_conversions_value`, `campaign_advertising_channel_type` |
| `meta*` / `facebook*` | Meta Ads | `date_start`, `spend`, `conversion`, `campaign_name` |
| `bing*` / `microsoft*` | Microsoft/Bing Ads | `TimePeriod`, `Spend`, `Revenue`, `CampaignType` |

Cost in Google Ads is in **micros** (÷ 1,000,000 to get dollars). All other channels use dollars.

## Output Format (`output/predictions.csv`)

| Column | Description |
|---|---|
| `forecast_horizon_days` | 30, 60, or 90 |
| `channel` | `google_ads`, `meta_ads`, `ms_ads`, `__ALL_CHANNELS__` |
| `campaign_name` | Individual campaign or `__CHANNEL_TOTAL__` / `__TOTAL__` |
| `campaign_type` | Search, Shopping, PMax, etc. |
| `projected_spend` | Projected total spend for the period |
| `revenue_p10` | 10th-percentile revenue (pessimistic) |
| `revenue_mean` | Expected (mean) revenue |
| `revenue_p90` | 90th-percentile revenue (optimistic) |
| `roas_p10` / `roas_mean` / `roas_p90` | Corresponding ROAS values |
| `ai_causal_summary` | AI-generated narrative (channel/total rows only) |

## Retraining

To retrain the model on new data:

```bash
python src/train_model.py --data-dir ./data --model-out ./pickle/model.pkl
```
