# CTR / Engagement Opportunity Scoring: Finding Pages That Rank Well But Get Ignored

**Author:** Talal Noor · FlyRank ML Internship Capstone

---

## Abstract

Many pages achieve strong search visibility but fail to convert that visibility into clicks — this project asks which visible pages most under-capture engagement relative to their ranking position. We build a page-level dataset of 11,571 content items from the FlyRank search warehouse, define an expected-CTR baseline from position-CTR curves, and train a gradient-boosted model to predict expected CTR from position, impression volume, session count, and scroll-engagement rate. Comparing actual to expected CTR yields a ranked "opportunity score," and the model beats the position-only baseline by 22.6% (MAE 0.222 vs 0.286). As an honesty check, 87.2% of our top-500 scored pages independently overlap with the warehouse's own pre-labeled `needs_ctr_fix` flag, despite that flag never being used as a training feature. The top opportunity pages cluster into two dominant reason-code patterns — high-volume CTR gaps and top-5-position pages still under-performing expected CTR — pointing to metadata/title mismatch rather than a ranking problem. We translate this into a ranked action list of 50 pages recommended for metadata review, prioritized by traffic-weighted click loss.

---

## Introduction / Problem Statement
Search visibility (rank position) and search engagement (click-through rate) are related but distinct outcomes. A page can rank well and still be ignored by searchers — a signal that something about how the result is presented (title, meta description, snippet) isn't matching intent, even though the ranking algorithm has judged the content relevant. Manually auditing pages for this mismatch doesn't scale across a large site. This project supports a concrete decision: **which pages should a content/SEO team review first for metadata or snippet improvements**, ranked by expected impact rather than gut feel.

---

## Data
- **Source:** FlyRank ML Internship warehouse release, `default_lanes/ai_opportunity.parquet` (Hugging Face, gated access: `FlyRank/internship-lanes`)
- **Grain:** one row per content item (`content_hash_id`) per client (`client_hash_id`) — a 90-day rolling snapshot, not raw daily/query-level events
- **Size:** 11,571 rows, 28 columns; 11,515 rows (99.5%) retained after the visibility filter
- **Fields used:** `avg_position_90d`, `impressions_90d`, `clicks_90d`, `ctr_90d`, `sessions_90d`, `scroll_rate_90d`, `trend_direction`, plus the warehouse's own pre-computed flags (`needs_ctr_fix`, `is_quick_win`, `health_score`) used only for post-hoc validation, never as model features
- **Exclusions:** pages below a minimum visibility threshold (**50 impressions** in the 90-day window) were excluded, since CTR is noisy/unreliable at very low impression counts. All identifiers in the warehouse are pre-hashed (`client_hash_id`, `content_hash_id`) — no client names, domains, raw query text, or credentials appear anywhere in this paper or its outputs, per program rules.

---

## Methodology
1. **Grain and split:** the warehouse release is a single 90-day rolling snapshot per content item, not a raw event log — there is no earlier/later window to split on. We therefore use a random 70/30 train/validation split (8,060 / 3,455 rows) to validate the CTR model, and treat the warehouse's own `needs_ctr_fix` / `is_quick_win` flags as an independent, out-of-band check on the final rankings (never used as model input) — this substitutes for a time-aware leakage check given the data's snapshot structure.
2. **Baseline:** median CTR by rounded average-position bucket, computed from the training split only.
3. **Model:** GradientBoostingRegressor predicting `ctr_90d` from `avg_position_90d`, `impressions_90d`, `sessions_90d`, and `scroll_rate_90d`. Chosen over linear regression because CTR-position relationships are non-linear (steep decay in top ranks, flattening after); scroll rate and session count add engagement signal beyond raw search position.
4. **Opportunity score:** `(expected_ctr − actual_ctr) × impressions_90d` — this weights the gap by traffic scale, so a small CTR gap on a high-impression page ranks above a large gap on a near-zero-traffic page, matching the actual business cost (clicks lost).
5. **Reason codes:** rule-based, explainable flags — `TOP_POSITION_LOW_CTR` (top-5 average position, still >30% below expected CTR), `HIGH_VOLUME_GAP` (above-median impressions with a positive CTR gap), `DECLINING_TREND` (warehouse-labeled declining trend), and `FLAGGED_NEEDS_CTR_FIX` (matches the warehouse's own pre-existing flag) — not a black-box explanation, so recommendations are auditable.
6. **Feature/label separation:** `needs_ctr_fix`, `is_quick_win`, and `health_score` are excluded from model features entirely and used only afterward, to check whether our independently-derived opportunity score agrees with FlyRank's own labeling — this avoids circular validation.

---

## Results
- **Model MAE: 0.222** vs **Baseline (position-bucket median) MAE: 0.286** — the model beats the position-only baseline by **22.6%**, confirming that impression volume, session count, and scroll rate carry real signal beyond position alone.
- **Validation against independent labels:** of the top 500 pages by our opportunity score, **87.2%** were independently pre-flagged `needs_ctr_fix` in the warehouse (a label never used in training) — strong external agreement for a purely data-derived ranking. Only 6.8% overlapped with `is_quick_win`, suggesting our score captures a largely distinct, CTR-specific opportunity set rather than duplicating the warehouse's general "quick win" flag.
- **Actual vs expected CTR scatter** (`ctr_opportunity_charts.png`, left panel): most points cluster near the diagonal, with a visible tail of pages well below the expected-CTR line — this tail is the opportunity set.
- **Opportunity score distribution** (`ctr_opportunity_charts.png`, right panel): heavily right-skewed — most content has little CTR gap, while a small population of high-impression, under-performing pages account for a disproportionate share of estimated lost clicks.
- **Reason codes among the top 50 opportunities:** two dominant patterns — `HIGH_VOLUME_GAP + FLAGGED_NEEDS_CTR_FIX` (29 pages, 58%) and `TOP_POSITION_LOW_CTR + HIGH_VOLUME_GAP + FLAGGED_NEEDS_CTR_FIX` (21 pages, 42%). Every single one of the top 50 opportunities also carried the warehouse's own `needs_ctr_fix` flag — full agreement at the very top of the ranking.

---

## Limitations & Honest Framing
- This is **observed association, not causal** — we do not claim that fixing metadata *will* raise CTR by any specific amount, only that these pages deviate most from what similar pages typically achieve.
- The dataset is a **90-day rolling snapshot**, not a raw time-series — we could not perform a true time-aware train/validation split (train on an earlier window, validate on a later one), since only one aggregated window per content item is available. The random split used instead validates the model's fit but does not test its stability across time.
- The 87.2% overlap with `needs_ctr_fix` is reassuring but not proof of correctness — that flag may itself be derived from a similar position/CTR heuristic within FlyRank's own pipeline, so the two methods could share blind spots rather than being fully independent.
- The expected-CTR model is trained on this warehouse's own population, so it reflects typical behavior across FlyRank's client base, not a universal CTR benchmark.
- `avg_position_90d` is itself a 90-day average; a page with high position volatility could show the same average as a stable page with a very different underlying pattern.
- Results should be treated as **decision-support** — a prioritized starting list for human review — not an automated ranking or content-quality judgment.

---

## Ranked Recommendations
Top 10 of 50 identified opportunities, all hashed/anonymized per program rules:

| Rank | Content ID | Position | Impressions (90d) | Actual CTR | Expected CTR | Reason Code | Suggested Action |
|------|---|---|---|---|---|---|---|
| 1 | `content_30c57ff3...` | 2.4 | 692,287 | 0.24 | 0.43 | Top-position, high-volume gap | Rewrite title/meta — ranks #2-3 but converts far below expectation |
| 2 | `content_99b543045...` | 2.5 | 512,738 | 0.17 | 0.34 | Top-position, high-volume gap | Same pattern — near-top rank, largest relative CTR shortfall in the set |
| 3 | `content_f894d8c9c...` | 6.7 | 330,275 | 0.19 | 0.41 | High-volume gap | Review snippet/meta; position 6-7 still has real headroom |
| 4 | `content_17ae923dd...` | 2.2 | 798,589 | 0.44 | 0.52 | High-volume gap | Highest-traffic page in the set; even a small CTR lift compounds |
| 5 | `content_858a8680e...` | 2.3 | 386,585 | 0.25 | 0.39 | Top-position, high-volume gap | Title/meta rewrite candidate |
| 6 | `content_ff26bd9f6...` | 5.3 | 76,741 | 0.94 | 1.66* | High-volume gap | *Model estimate exceeds realistic CTR ceiling here — flag for manual review rather than automated action |
| 7 | `content_feb337484...` | 4.9 | 190,352 | 0.56 | 0.84 | Top-position, high-volume gap | Declining trend — prioritize for review before further drop |
| 8 | `content_a6a3bf85c...` | 7.1 | 303,909 | 0.13 | 0.30 | High-volume gap | Lowest CTR in top 10 relative to volume — high-priority rewrite |
| 9 | `content_af9ef4139...` | 2.1 | 238,740 | 0.36 | 0.57 | Top-position, high-volume gap | Best-ranked page in the set still under-converting |
| 10 | `content_6d105050b...` | 4.2 | 412,650 | 0.22 | 0.34 | Top-position, high-volume gap | Metadata review candidate |

Full ranked list of 50 (with all fields) is available in `work/top_opportunities.csv`. Every one of the top 50 pages independently carries the warehouse's own `needs_ctr_fix` flag, and all are `content_type: keyword article` — worth noting as a possible content-type concentration rather than a general site-wide pattern.

---

## Reproducibility
- Capstone notebook: `work/capstone_ctr_opportunity_scoring.py`
- Repo: [github.com/talalnoor/flyrank-ctr-capstone](https://github.com/talalnoor/flyrank-ctr-capstone)
- Data: FlyRank ML Internship warehouse (Hugging Face, gated — see repo resources)

---

## Acknowledgments & Data Credit
Built on the FlyRank ML Internship dataset — [flyrank.ai](https://flyrank.ai)