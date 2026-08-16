# CTR / Engagement Opportunity Scoring — FlyRank ML Internship Capstone
# Talal Noor
#
# Dataset: FlyRank/internship-lanes (Hugging Face, gated)
# File: default_lanes/ai_opportunity.parquet
# Real schema confirmed via direct download + pandas inspection.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
# On your machine: point this at your HF cache path (the one printed by
# hf_hub_download) OR copy the file into your project as data/ai_opportunity.parquet
DATA_PATH = r"C:\Users\Lenovo\.cache\huggingface\hub\datasets--FlyRank--internship-lanes\snapshots\030477582f2004c0fc8f7c098031fa88f91d57a9\default_lanes\ai_opportunity.parquet"

df = pd.read_parquet(DATA_PATH)
print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
print(df.columns.tolist())

# ---------------------------------------------------------------------------
# 2. FILTER TO VISIBLE, CTR-RELEVANT POPULATION
# ---------------------------------------------------------------------------
# Only score pages with meaningful visibility (impressions), since CTR
# estimates are unreliable/noisy on near-zero-impression pages.
VISIBILITY_MIN_IMPRESSIONS = 50
visible = df[df["impressions_90d"] >= VISIBILITY_MIN_IMPRESSIONS].copy()
print(f"{len(visible):,} / {len(df):,} rows meet the visibility threshold "
      f"(>= {VISIBILITY_MIN_IMPRESSIONS} impressions in 90d)")

# ---------------------------------------------------------------------------
# 3. TRAIN / VALIDATION SPLIT
# ---------------------------------------------------------------------------
# This is a 90-day snapshot per content item, not a raw time series, so
# there's no future window to hold out. We use a random split for model
# validation, and cross-check final rankings against the dataset's own
# trend_direction / pre-computed flags as an honesty check (Section 8).
train, val = train_test_split(visible, test_size=0.3, random_state=42)
print(f"Train: {len(train)}  Val: {len(val)}")

# ---------------------------------------------------------------------------
# 4. BASELINE: expected CTR from position bucket (median CTR per rounded position)
# ---------------------------------------------------------------------------
train["position_bucket"] = train["avg_position_90d"].round().clip(1, 20)
baseline_curve = train.groupby("position_bucket")["ctr_90d"].median().to_dict()
global_median_ctr = train["ctr_90d"].median()

def expected_ctr_baseline(pos):
    bucket = np.clip(round(pos), 1, 20)
    return baseline_curve.get(bucket, global_median_ctr)

visible["expected_ctr_baseline"] = visible["avg_position_90d"].apply(expected_ctr_baseline)

# ---------------------------------------------------------------------------
# 5. MODEL: predict expected CTR from position + volume + engagement signals
# ---------------------------------------------------------------------------
features = ["avg_position_90d", "impressions_90d", "sessions_90d", "scroll_rate_90d"]
train_X, train_y = train[features], train["ctr_90d"]
val_X, val_y = val[features], val["ctr_90d"]

model = GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=200)
model.fit(train_X, train_y)

val_pred = model.predict(val_X)
baseline_pred = val["avg_position_90d"].apply(expected_ctr_baseline)

model_mae = mean_absolute_error(val_y, val_pred)
baseline_mae = mean_absolute_error(val_y, baseline_pred)
improvement_pct = (baseline_mae - model_mae) / baseline_mae * 100
print(f"Model MAE: {model_mae:.4f}  |  Baseline MAE: {baseline_mae:.4f}  |  "
      f"Improvement: {improvement_pct:.1f}%")

# ---------------------------------------------------------------------------
# 6. SCORE FULL VISIBLE POPULATION — OPPORTUNITY GAP
# ---------------------------------------------------------------------------
visible["expected_ctr_model"] = model.predict(visible[features])
visible["ctr_gap"] = visible["expected_ctr_model"] - visible["ctr_90d"]
visible["opportunity_score"] = visible["ctr_gap"] * visible["impressions_90d"]

ranked = visible.sort_values("opportunity_score", ascending=False)

# ---------------------------------------------------------------------------
# 7. REASON CODES (rule-based, explainable)
# ---------------------------------------------------------------------------
def reason_code(row):
    reasons = []
    if row["avg_position_90d"] <= 5 and row["ctr_gap"] > 0.3 * row["expected_ctr_model"]:
        reasons.append("TOP_POSITION_LOW_CTR")
    if row["ctr_gap"] > 0 and row["impressions_90d"] > visible["impressions_90d"].median():
        reasons.append("HIGH_VOLUME_GAP")
    if row.get("trend_direction") == "declining":
        reasons.append("DECLINING_TREND")
    if row.get("needs_ctr_fix"):
        reasons.append("FLAGGED_NEEDS_CTR_FIX")
    if not reasons:
        reasons.append("REVIEW_GENERAL")
    return ",".join(reasons)

ranked["reason_code"] = ranked.apply(reason_code, axis=1)

# ---------------------------------------------------------------------------
# 8. HONESTY CHECK: does our score line up with the dataset's own
# pre-labeled needs_ctr_fix / is_quick_win flags?
# ---------------------------------------------------------------------------
top_500 = ranked.head(500)
overlap_needs_ctr_fix = top_500["needs_ctr_fix"].mean() if "needs_ctr_fix" in top_500 else None
overlap_quick_win = top_500["is_quick_win"].mean() if "is_quick_win" in top_500 else None
print(f"Of our top 500 opportunity-scored pages: "
      f"{overlap_needs_ctr_fix:.1%} are pre-flagged needs_ctr_fix, "
      f"{overlap_quick_win:.1%} are pre-flagged is_quick_win")

# ---------------------------------------------------------------------------
# 9. OUTPUT: TOP OPPORTUNITIES
# ---------------------------------------------------------------------------
top_opportunities = ranked[[
    "client_hash_id", "content_hash_id", "content_type", "avg_position_90d",
    "impressions_90d", "clicks_90d", "ctr_90d", "expected_ctr_model",
    "ctr_gap", "opportunity_score", "reason_code", "trend_direction", "health_score"
]].head(50)

top_opportunities.to_csv("top_opportunities.csv", index=False)
print(top_opportunities.head(10))

# ---------------------------------------------------------------------------
# 10. CHARTS
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(visible["expected_ctr_model"], visible["ctr_90d"], alpha=0.3, s=10)
lims = [0, max(visible["expected_ctr_model"].max(), visible["ctr_90d"].max())]
axes[0].plot(lims, lims, "r--", label="Expected = Actual")
axes[0].set_xlabel("Expected CTR (model)")
axes[0].set_ylabel("Actual CTR (90d)")
axes[0].set_title("Actual vs Expected CTR")
axes[0].legend()

axes[1].hist(visible["opportunity_score"], bins=40)
axes[1].set_xlabel("Opportunity Score")
axes[1].set_ylabel("Number of Pages")
axes[1].set_title("Opportunity Score Distribution")

plt.tight_layout()
plt.savefig("ctr_opportunity_charts.png", dpi=150)
print("Saved charts and top_opportunities.csv")

# ---------------------------------------------------------------------------
# 11. SUMMARY STATS FOR THE PAPER
# ---------------------------------------------------------------------------
print("\n--- SUMMARY FOR PAPER ---")
print(f"Total rows in dataset: {len(df):,}")
print(f"Visible population (>= {VISIBILITY_MIN_IMPRESSIONS} impressions): {len(visible):,}")
print(f"Model MAE: {model_mae:.4f} | Baseline MAE: {baseline_mae:.4f} | Improvement: {improvement_pct:.1f}%")
print("Reason code breakdown (top 50):")
print(top_opportunities["reason_code"].value_counts())