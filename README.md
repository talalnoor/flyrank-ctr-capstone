# FlyRank ML Capstone — CTR / Engagement Opportunity Scoring

**Deployed paper:** https://talalnoor.github.io/flyrank-ctr-capstone/

## Overview
This capstone identifies search pages that rank well but under-capture clicks relative to expected CTR, using the FlyRank ML Internship warehouse dataset. A gradient-boosted model estimates expected CTR from position, impressions, sessions, and scroll engagement; the gap between expected and actual CTR — weighted by traffic — produces a ranked "opportunity score" with explainable reason codes for each flagged page.

## Structure
- `work/` — capstone notebook (`capstone_ctr_opportunity_scoring.py`), `top_opportunities.csv`, and chart output
- `docs/` — deployed paper source (`index.md`), served via GitHub Pages
- `submission/paper_url.txt` — the live deployed paper URL

## Key results
- Model beats the position-only baseline by 22.6% (MAE 0.222 vs 0.286)
- 87.2% of the top 500 opportunity-scored pages independently overlap with the warehouse's own `needs_ctr_fix` flag — a label never used in training

Full methodology, limitations, and ranked recommendations are in the deployed paper linked above.