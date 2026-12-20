# Capstone Report — Refresh / Content Opportunity Scoring (Lane 2)

- **Author:** Shrimanta Satpati (`https://github.com/shrimantasatpati`)
- **Lane:** Lane 2 — Refresh / Content Opportunity Scoring
- **Repo:** `https://github.com/shrimantasatpati/flyrank-ml-internship`
- **Deployed Paper:** `https://shrimantasatpati.github.io/flyrank-ml-internship/`
- **Date:** 2026-12-21

## 0. Abstract

Editorial teams managing tens of thousands of search-indexed pages need an honest, capacity-bounded way to decide which existing visible pages to review first before traffic erodes. Using the pseudonymized `FlyRank/internship-warehouse` release (`v20260703`, `78.8M` daily rows across `104` clients), we construct three strictly non-overlapping temporal cohorts (`Feb–Mar → Apr`, `Mar–Apr → May`, and a sealed `Apr–May → Jun 2026` test cohort of `102,917` pages across `40` clients) predicting a `>20%` next-month impression decline. Removing `28` client-fingerprinting static metadata columns and training a `16`-feature behavioral Random Forest raised unseen-client `7`-client holdout ROC AUC from `0.519` → `0.711`, `5`-fold `GroupKFold` AUC from `0.611` → `0.652`, and `May` out-of-time AUC from `0.681` → `0.704` (`P@50 = 1.000`). On the one-shot blind **June 2026** sealed test cohort (`base rate = 0.685`), a `60/40` blend of the `16`-feature Random Forest and our frozen `ML-07` rule baseline achieved `ROC AUC = 0.668` (vs. `0.614` baseline), `Average Precision = 0.809` (vs. `0.774`), `P@50 = 0.900`, `P@100 = 0.930`, and `P@500 = 0.982`. All outputs serve as public-safe **decision-support** rankings paired with reason codes, a client fairness cap, and mandatory human review rather than causal recovery claims.

## 1. Problem framing

- **Decision improved:** Weekly prioritization of the top-`K` (`K = 50`) existing visible pages (`imp_prev >= 100`) to place at the front of the editorial content-refresh queue.
- **Who acts & how:** FlyRank content editors and SEO strategists review the ranked candidates, inspect transparent reason codes alongside live SERP/tracking context, and decide whether to refresh content, refine title/meta snippets, expand thin coverage, or monitor.
- **Unit of analysis:** One pseudonymized content item (`client_hash_id, content_hash_id`) evaluated at a monthly decision date `t_0`.
- **Cost of a wrong call:** False positives waste limited editor hours on stable pages; false negatives allow high-impression assets to lose visibility unmonitored. Because weekly capacity (`50` pages) is `<0.05%` of eligible inventory (`102,917` pages in Cohort C), **top-K precision** paired with cohort base rate and global **ROC AUC / AP** matters far more than raw threshold accuracy.
- **Why ML helps beyond a plain rule:** In the starter slice, a simple `days_since_last_update >= 180` staleness filter missed `99.84%` (`9,945 / 9,961`) of declining visible pages. On the warehouse panel, decline risk depends on non-linear interactions across short-term momentum, ranking volatility, visibility, and CTR inside each position tier.

## 2. Data safety

- **Release & scale:** `FlyRank/internship-warehouse` (`v20260703`, gated Parquet release on Hugging Face): `dim_clients` (`104` rows), `dim_content` (`519,606` rows), `fact_content_daily_performance` (`78,835,655` daily rows, `2025-01-27 → 2026-06-30`), and `fact_content_query_90d` (`2,414,248` rows).
- **Verified data-contract checks (`ML-04`):**
  - Mid-panel `month=2026-03` (`9,841,378` rows): `0` duplicate `(report_date, client_hash_id, content_hash_id)` grain keys.
  - Three-valued availability filtered explicitly with `IS TRUE` (`2026-03`: `3,611,061` GSC rows; `413,966` GA4 TRUE, `6,408,671` FALSE, `3,018,741` NULL).
  - Unbalanced client panel: `67` clients with `has_gsc_access IS TRUE`, `41` started by `2026-02-01`, `10` with `12+` months history.
- **Deliberately excluded (leakage & snapshot drift):**
  - **`fact_content_query_90d` (all columns):** SQL window check proved it spans `2026-04-02 → 2026-06-30`, overlapping **all three** outcome months.
  - **`content_updated_date` & `last_optimized_date`:** Exported as `2026-07-03` snapshot state — `382,739` rows (`73.7%`) updated after `2026-03-31` and `45,396` optimized after `2026-03-31`.
  - **`is_deleted` / `is_published`:** Excluded from population filtering to avoid outcome-window survivorship bias.
  - **`client_hash_id`, `content_hash_id`, `keyword_hash_id`, `url_hash_id`:** Grouping, joining, splitting, and audit only — never model features.
- **Public-safety confirmation:** Zero client names, domains, URLs, titles, raw search queries, dataset CSVs, Parquet dumps, or credentials appear anywhere in the repository or deployed paper. Automated grep and GitHub Actions `data-leak-check` enforce this on every push.

## 3. Baseline

Frozen, zero-fit rule baseline (`ML-07`, `attach_baseline_score()` in `work/scripts/warehouse_utils.py`):

```text
baseline_score = 0.25 * rank_desc(imp_within_month_ratio)
               + 0.15 * rank_desc(imp_mom_log_diff)
               + 0.25 * rank(log1p(imp_prev))
               + 0.20 * position_vulnerability (1.0 for pos 10-30, 0.6 for <10, 0.3 else)
               + 0.15 * rank(content_age_days)
```

Before scoring, signal mini-tests on Cohort A (`n = 80,726`) confirmed **in-month momentum** (`<0.60` vs `>1.25`: `0.840` vs `0.395` decline rate in Apr; `0.808` vs `0.429` in May — **`CONFIRMED`**) and **CTR `<0.30%` within position tier** (`page_1`: `+24.6pp` gap; `striking`: `+15.5pp` gap — **`CONFIRMED`**), while **content age** was non-monotonic (`365+d` `0.502` vs `30–90d` `0.495` — **`MIXED`**).

Frozen baseline scores (always alongside exact base rate):
- Cohort A full (`n = 80,726`, base `0.549`): `P@50 = 0.760`, `ROC AUC = 0.569`, `AP = 0.609`
- Cohort A `7`-client holdout (`n = 4,736`, base `0.843`): `P@50 = 0.960`, `ROC AUC = 0.691`, `AP = 0.917`
- Cohort B out-of-time May (`n = 98,275`, base `0.563`): `P@50 = 0.860`, `ROC AUC = 0.589`, `AP = 0.657`
- Sealed Cohort C June (`n = 102,917`, base `0.685`): `P@50 = 0.860`, `P@500 = 0.962`, `ROC AUC = 0.614`, `AP = 0.774`

## 4. Model / analysis

- **Target definition (one sentence):** `y_decline_20pct = 1` when a page's strictly next-month GSC impressions (`imp_target`) fall below `80%` of its prior-month impressions (`imp_prev >= 100`).
- **Final feature set (`16` portable behavioral signals, `PORTABLE_NUM_FEATURES`):** `log_imp_prev`, `log_imp_early`, `imp_mom_log_diff`, `imp_within_month_ratio`, `ctr_prev_pct`, `avg_pos_prev`, `has_pos_prev`, `pos_std_prev`, `days_with_imp_prev`, `days_with_imp_early`, `weekend_imp_share_prev`, `imp_early_present`, `ga4_avail_prev`, `log_sess_prev`, `eng_rate_prev_pct`, `scroll_rate_prev_pct`.
- **Key modeling insight (`ML-09` ablation):** Dropping `28` static metadata/one-hot columns (`word_count`, `char_count`, `url_char_count`, `category_count`, `competition`, `cpc`, `search_volume`, `content_age_days`, `content_type`, `main_intent`) prevented tree models from memorizing client-level base rates (which ranged from `0.0%` to `100.0%` across Cohort A's `27` clients).
- **Final scoring model:** `RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=100, max_features="sqrt", class_weight="balanced_subsample", random_state=42)` trained on Cohorts A+B (`179,001` rows, `38` clients), blended `60/40` with the frozen `ML-07` rule score (`0.60 * RF + 0.40 * baseline`) to combine top-100 ML precision with deep-queue (`K = 500`) baseline stability.

## 5. Evaluation

### A. Ablation — Before (44 feats) vs. After (16 portable behavioral signals)

| Split / Metric | BEFORE (44 feats) | AFTER (16 portable) | Delta |
|---|---:|---:|---:|
| RF Naive Random Split AUC | 0.7877 | 0.7578 | -0.0299 (less memorization) |
| RF Cohort A 7-client Holdout AUC | 0.5194 | 0.7110 | **+0.1916** |
| RF Cohort A 5-fold `GroupKFold` OOF AUC | 0.6113 | 0.6519 | **+0.0406** |
| RF Cohort A 5-fold `GroupKFold` OOF AP | 0.6296 | 0.6894 | **+0.0598** |
| RF Cohort B Out-of-Time May AUC | 0.6805 | 0.7039 | **+0.0234** |
| RF Cohort B Out-of-Time May AP | 0.7361 | 0.7682 | **+0.0321** |
| LR Cohort A 7-client Holdout AUC | 0.4860 | 0.6244 | **+0.1384** |

### B. One-Shot Blind Sealed Test — Cohort C (`Apr–May → Jun 2026`, `n = 102,917`, `40` clients incl. `5` unseen, base rate `0.685`)

| Method | Base Rate | P@20 | P@50 | P@100 | P@500 | ROC AUC | Avg Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (prior) | 0.685 | 0.750 | 0.700 | 0.700 | 0.678 | 0.5000 | 0.6850 |
| Baseline Rule (ML-07 frozen) | 0.685 | 0.850 | 0.860 | 0.880 | 0.962 | 0.6144 | 0.7742 |
| LogisticRegression (16 portable) | 0.685 | 0.800 | 0.760 | 0.830 | 0.860 | 0.5591 | 0.7246 |
| RandomForest (16 portable) | 0.685 | **0.900** | **0.880** | **0.900** | 0.916 | **0.6566** | **0.8028** |
| Blended (`0.60*RF + 0.40*Base`, ML-10) | 0.685 | 0.850 | **0.900** | **0.930** | **0.982** | **0.6676** | **0.8093** |

*Error analysis highlights (`ML-08`):* Performance was strongest on mid-to-high visibility pages (`1K–5K` imp: `AUC = 0.702`), weaker on ultra-high-volume `5K+` pages (`AUC = 0.577`) where brand/SERP events dominate, and top false positives often had sharp late-month dips (`H2/H1 ≈ 0.26`) that bounced back sharply the following month (mean reversion). Deliberate leak-injection test (`pct_change_target`) spiked AUC to `1.0000`, confirming the harness catches leaks.

## 6. Interpretation

- **Top behavioral signals (permutation AUC drop on Cohort B):** `imp_within_month_ratio` (`+0.1060`), `pos_std_prev` (`+0.0265`), and `ctr_prev_pct` (`+0.0248`) dominated — all plausible pre-decision indicators of weakening momentum, unstable rankings, or click-capture friction.
- **Negative / nuanced results worth keeping:**
  - `LogisticRegression` lost to the frozen rule on sealed June (`AUC = 0.559` vs `0.614`), confirming non-linear tree models handle skewed base-rate shifts better.
  - Content age alone was non-monotonic (`MIXED` in `ML-07`), contrary to simple "older always decays faster" assumptions.
  - In Cohort A, `keyword_hash_id` was effectively 1:1 per content item (`0 / 43,572` multi-URL groups), so query-level cannibalization must be audited manually via Search Console rather than inferred from `dim_content` alone.

## 7. Recommendation

Deploy the blended `60/40` score as a **weekly human-in-the-loop triage queue** with a **client fairness cap (`max 10 pages per client` in Top-50)** — verified on June 2026 to hit **`46 / 50` (`0.920`)** declining pages across `10` distinct clients (vs `45 / 50` uncapped across `9`). Across the top `1,000` Cohort C pages (`0.97%` of inventory), `5.31M` prior-month impressions were concentrated with a **`96.8%`** observed June decline rate (`P1_top_50`: `0.900`, `P2_51_250`: `0.990`, `P3_251_1000`: `0.967`).

- **Pre-edit checklist:** Verify GSC tracking continuity, client-wide drop rate, query-level cannibalization, live SERP zero-click features, and business relevance.
- **No-go automation:** Never auto-rewrite, auto-publish, auto-redirect, or auto-delete pages from a model score alone.
- **Monitoring / retrain triggers:** Observed base rates jumped `+13.6pp` from April (`0.549`) to June (`0.685`), crossing our `±10pp` recalibration trigger; retrain monthly on rolling 2-month windows and pause if out-of-time `ROC AUC < 0.60` or `P@50` lift `< +5pp` above base rate.

## 8. Reproducibility

- **Repo & notebooks:** `https://github.com/shrimantasatpati/flyrank-ml-internship`
  - `work/notebooks/w01_research_question.ipynb` (`ML-02`)
  - `work/notebooks/w02_ml_task_framing.ipynb` (`ML-03`)
  - `work/notebooks/w03_data_contract.ipynb` (`ML-04`)
  - `work/notebooks/w04_baseline_score.ipynb` (`ML-07`)
  - `work/notebooks/w05_model.ipynb` (`ML-08`)
  - `work/notebooks/w06_validation_audit.ipynb` (`ML-09`)
  - `work/notebooks/w07_action_playbook.ipynb` (`ML-10`)
  - `work/notebooks/capstone.ipynb` (`ML-11` + `ML-12`)
- **Sealed holdout receipts committed:** `work/scripts/run_sealed_june_eval.py` and `work/outputs/sealed_june_2026_results.json` (plus `ml04_contract_receipt.json`, `ml07_baseline_receipt.json`, `ml08_model_receipt.json`, `ml09_ablation_receipt.json`, `ml10_playbook_receipt.json`).
- **Environment & seeds:** `SEED = 42`; `scikit-learn 1.9.1`, `numpy 2.4.6`, `pandas 3.1.2`, `duckdb 2.0.1`, `Python 3.11.4`.
- **Fresh-clone rerun:** Install `requirements.txt`, configure `HF_TOKEN` (Read token after accepting the Hugging Face gate), run `work/scripts/run_sealed_june_eval.py` and execute notebooks `w03` → `w07` → `capstone` top-to-bottom.

## 9. Acknowledgments & data credit

Built on the **FlyRank ML Internship dataset** — [FlyRank](https://flyrank.ai) (`FlyRank/internship-warehouse`, `v20260703`, pseudonymized research and education release).
