"""Shared helpers for FlyRank ML Internship Lane 2 (Refresh / Content Opportunity Scoring).

All heavy scans over `hf://datasets/FlyRank/internship-warehouse` run once via DuckDB
and cache compact aggregates under `work/outputs/cache/` (gitignored via *.parquet).
No credentials, client names, URLs, or raw queries are ever stored or returned.
"""
from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd


def find_repo_root() -> Path:
    cur = Path.cwd().resolve()
    while not (cur / "data" / "raw").is_dir() and cur.parent != cur:
        cur = cur.parent
    return cur


ROOT = find_repo_root()
CACHE_DIR = ROOT / "work" / "outputs" / "cache"
OUT_DIR = ROOT / "work" / "outputs"
FIG_DIR = ROOT / "work" / "figures"

REL = "hf://datasets/FlyRank/internship-warehouse"
SEED = 42

# Strictly pre-decision observable features (NO IDs, NO label-derived, NO post-t0 snapshot dates)
MODEL_NUM_FEATURES = [
    "imp_prev",
    "log_imp_prev",
    "imp_early",
    "log_imp_early",
    "imp_mom_log_diff",
    "imp_within_month_ratio",
    "clk_prev",
    "log_clk_prev",
    "ctr_prev_pct",
    "avg_pos_prev",
    "has_pos_prev",
    "pos_std_prev",
    "days_with_imp_prev",
    "days_with_imp_early",
    "weekend_imp_share_prev",
    "imp_early_present",
    "ga4_avail_prev",
    "log_sess_prev",
    "eng_rate_prev_pct",
    "scroll_rate_prev_pct",
    "has_ai_sess_prev",
    "content_age_days",
    "log_search_volume",
    "has_search_volume",
    "competition",
    "cpc",
    "word_count",
    "has_word_count",
    "char_count",
    "keyword_token_count",
    "url_char_count",
    "category_count",
]

MODEL_CAT_FEATURES = [
    "content_type",
    "competition_level",
    "main_intent",
]

# Portable behavioral-only signals (ML-09 validated ablation — drops static client fingerprints!)
PORTABLE_NUM_FEATURES = [
    "log_imp_prev",
    "log_imp_early",
    "imp_mom_log_diff",
    "imp_within_month_ratio",
    "ctr_prev_pct",
    "avg_pos_prev",
    "has_pos_prev",
    "pos_std_prev",
    "days_with_imp_prev",
    "days_with_imp_early",
    "weekend_imp_share_prev",
    "imp_early_present",
    "ga4_avail_prev",
    "log_sess_prev",
    "eng_rate_prev_pct",
    "scroll_rate_prev_pct",
]

# Context / grouping / audit columns (NEVER passed as model features)
CONTEXT_COLS = ["client_hash_id", "content_hash_id", "keyword_hash_id", "url_hash_id"]

# Month metadata helper
MONTH_ENDS = {
    "2026-02": "2026-02-28",
    "2026-03": "2026-03-31",
    "2026-04": "2026-04-30",
    "2026-05": "2026-05-31",
    "2026-06": "2026-06-30",
}


def load_hf_token(prompt_if_missing: bool = False) -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        env_path = ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("HF_TOKEN="):
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not tok:
        try:
            from google.colab import userdata  # type: ignore

            tok = userdata.get("HF_TOKEN")
        except Exception:
            pass
    if not tok and prompt_if_missing:
        tok = getpass.getpass("Paste your Hugging Face READ token (hf_...): ")
    return tok or None


def get_duckdb_con(use_hf: bool = False, memory_limit: str = "750MB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{memory_limit}';")
    con.execute("PRAGMA threads=2;")
    if use_hf:
        tok = load_hf_token(prompt_if_missing=True)
        if not tok:
            raise RuntimeError("HF_TOKEN required to query hf://datasets/FlyRank/internship-warehouse")
        con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{tok}')")
    return con


def ensure_dirs() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def precision_at_k(y_true: Iterable[int], scores: Iterable[float], k: int) -> float:
    y = np.asarray(list(y_true), dtype=np.float32)
    s = np.asarray(list(scores), dtype=np.float64)
    if len(y) == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y))
    order = np.argsort(-s, kind="mergesort")[:k_eff]
    return float(y[order].mean())


def make_client_holdout_split(
    client_series: pd.Series,
    y_series: pd.Series | np.ndarray,
    test_frac: float = 0.25,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    clients = client_series.fillna("unknown").astype(str).to_numpy()
    y = np.asarray(y_series)
    unique_clients = np.unique(clients)
    rng = np.random.default_rng(seed)
    # Try deterministic permutation that keeps both classes present in train & test
    for offset in range(10):
        perm = np.random.default_rng(seed + offset).permutation(unique_clients)
        n_test = max(2, int(round(len(perm) * test_frac)))
        test_set = set(perm[:n_test])
        test_mask = np.isin(clients, list(test_set))
        tr_idx = np.flatnonzero(~test_mask)
        te_idx = np.flatnonzero(test_mask)
        if len(np.unique(y[tr_idx])) == 2 and len(np.unique(y[te_idx])) == 2:
            return tr_idx, te_idx
    raise RuntimeError("Could not build valid two-class client holdout split.")


def build_cohort_df(
    feat_ym1: str,
    feat_ym2: str,
    target_ym: str,
    min_imp_prev: int = 100,
    min_age_days: int = 30,
) -> pd.DataFrame:
    """Build one strictly causal cohort frame (1 row = 1 client_hash_id x content_hash_id at t0).

    Feature window: [feat_ym1, feat_ym2] ONLY (plus static metadata known at or before t0).
    Target window:  [target_ym] strictly AFTER feat_ym2 end date.
    Population filter uses ONLY information known at or before t0 (NO is_deleted outcome filter).
    """
    t0 = MONTH_ENDS[feat_ym2]
    con = get_duckdb_con(use_hf=False)
    c = CACHE_DIR.as_posix()

    sql = f"""
        WITH eligible_clients AS (
            SELECT client_hash_id
            FROM read_parquet('{c}/dim_clients.parquet')
            WHERE has_gsc_access IS TRUE
              AND gsc_data_start <= DATE '{feat_ym1}-01'
        ),
        e AS (SELECT * FROM read_parquet('{c}/monthly_{feat_ym1}.parquet')),
        p AS (SELECT * FROM read_parquet('{c}/monthly_{feat_ym2}.parquet')),
        t AS (SELECT * FROM read_parquet('{c}/monthly_{target_ym}.parquet')),
        dc AS (
            SELECT
                client_hash_id, content_hash_id, keyword_hash_id, url_hash_id,
                keyword_char_count, keyword_token_count, url_char_count,
                content_created_date, content_type, search_volume,
                competition, competition_level, cpc, main_intent,
                category_count, char_count, word_count
            FROM read_parquet('{c}/dim_content.parquet')
        )
        SELECT
            p.client_hash_id,
            p.content_hash_id,
            dc.keyword_hash_id,
            dc.url_hash_id,
            -- Core volume & momentum (feature window ONLY)
            p.imp::DOUBLE AS imp_prev,
            COALESCE(e.imp, 0)::DOUBLE AS imp_early,
            p.clk::DOUBLE AS clk_prev,
            COALESCE(e.clk, 0)::DOUBLE AS clk_early,
            p.days_with_imp::DOUBLE AS days_with_imp_prev,
            COALESCE(e.days_with_imp, 0)::DOUBLE AS days_with_imp_early,
            CASE WHEN e.imp IS NOT NULL AND e.imp > 0 THEN 1.0 ELSE 0.0 END AS imp_early_present,
            CASE WHEN p.imp > 0 THEN p.sum_pos_weighted / p.imp ELSE 0.0 END AS avg_pos_prev,
            CASE WHEN p.days_with_pos > 0 AND p.sum_pos_weighted > 0 THEN 1.0 ELSE 0.0 END AS has_pos_prev,
            COALESCE(p.pos_std, 0.0)::DOUBLE AS pos_std_prev,
            CASE WHEN p.imp > 0 THEN p.imp_weekend::DOUBLE / p.imp ELSE 0.0 END AS weekend_imp_share_prev,
            CASE WHEN (p.imp_first_half + 10.0) > 0 THEN (p.imp_second_half + 10.0) / (p.imp_first_half + 10.0) ELSE 1.0 END AS imp_within_month_ratio,
            -- GA4 (strictly gated on ga4_days_avail > 0 from IS TRUE aggregation)
            CASE WHEN p.ga4_days_avail > 0 THEN 1.0 ELSE 0.0 END AS ga4_avail_prev,
            p.sess::DOUBLE AS sess_prev,
            CASE WHEN p.ga4_days_avail > 0 AND p.sess > 0 THEN (p.eng_sess::DOUBLE / p.sess) * 100.0 ELSE 0.0 END AS eng_rate_prev_pct,
            CASE WHEN p.ga4_days_avail > 0 AND p.pv > 0 THEN (p.scrolls::DOUBLE / p.pv) * 100.0 ELSE 0.0 END AS scroll_rate_prev_pct,
            CASE WHEN p.ga4_days_avail > 0 AND p.ai_sess > 0 THEN 1.0 ELSE 0.0 END AS has_ai_sess_prev,
            -- Static metadata (NO content_updated_date / last_optimized_date — post-t0 snapshot drift!)
            DATEDIFF('day', dc.content_created_date, DATE '{t0}')::DOUBLE AS content_age_days,
            COALESCE(dc.search_volume, 0)::DOUBLE AS search_volume_raw,
            CASE WHEN dc.search_volume IS NOT NULL THEN 1.0 ELSE 0.0 END AS has_search_volume,
            COALESCE(dc.competition, 0.0)::DOUBLE AS competition,
            COALESCE(dc.cpc, 0.0)::DOUBLE AS cpc,
            COALESCE(dc.word_count, 0)::DOUBLE AS word_count,
            CASE WHEN dc.word_count IS NOT NULL THEN 1.0 ELSE 0.0 END AS has_word_count,
            COALESCE(dc.char_count, 0)::DOUBLE AS char_count,
            COALESCE(dc.keyword_token_count, 0)::DOUBLE AS keyword_token_count,
            COALESCE(dc.url_char_count, 0)::DOUBLE AS url_char_count,
            COALESCE(dc.category_count, 0)::DOUBLE AS category_count,
            COALESCE(dc.content_type, 'unknown') AS content_type,
            COALESCE(dc.competition_level, 'unknown') AS competition_level,
            COALESCE(dc.main_intent, 'unknown') AS main_intent,
            -- STRICTLY FUTURE target month columns (NEVER features!)
            COALESCE(t.imp, 0)::DOUBLE AS imp_target,
            COALESCE(t.clk, 0)::DOUBLE AS clk_target
        FROM p
        INNER JOIN eligible_clients ec ON p.client_hash_id = ec.client_hash_id
        INNER JOIN dc ON p.client_hash_id = dc.client_hash_id AND p.content_hash_id = dc.content_hash_id
        LEFT JOIN e ON p.client_hash_id = e.client_hash_id AND p.content_hash_id = e.content_hash_id
        LEFT JOIN t ON p.client_hash_id = t.client_hash_id AND p.content_hash_id = t.content_hash_id
        WHERE p.imp >= {min_imp_prev}
          AND dc.content_created_date <= DATE '{t0}' - INTERVAL {min_age_days} DAY
    """
    df = con.execute(sql).df()
    # Derived strictly pre-decision transforms
    df["log_imp_prev"] = np.log1p(df["imp_prev"]).astype(np.float32)
    df["log_imp_early"] = np.log1p(df["imp_early"]).astype(np.float32)
    df["imp_mom_log_diff"] = (df["log_imp_prev"] - df["log_imp_early"]).astype(np.float32)
    df["log_clk_prev"] = np.log1p(df["clk_prev"]).astype(np.float32)
    df["ctr_prev_pct"] = np.where(df["imp_prev"] > 0, df["clk_prev"] / df["imp_prev"] * 100.0, 0.0).astype(np.float32)
    df["log_sess_prev"] = np.log1p(df["sess_prev"]).astype(np.float32)
    df["log_search_volume"] = np.log1p(df["search_volume_raw"]).astype(np.float32)

    # Observed future target: >20% impression drop in target_ym vs feat_ym2
    df["pct_change_target"] = (df["imp_target"] - df["imp_prev"]) / df["imp_prev"] * 100.0
    df["y_decline_20pct"] = (df["imp_target"] < 0.80 * df["imp_prev"]).astype(np.int8)

    # Downcast numeric feature columns to float32 for lean memory
    for col in MODEL_NUM_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    for col in MODEL_CAT_FEATURES:
        df[col] = df[col].fillna("unknown").astype(str)
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    fit_columns: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    num = df[MODEL_NUM_FEATURES].astype(np.float32)
    cats = pd.get_dummies(df[MODEL_CAT_FEATURES].astype(str), prefix=MODEL_CAT_FEATURES, dtype=np.float32)
    X_df = pd.concat([num.reset_index(drop=True), cats.reset_index(drop=True)], axis=1)
    if fit_columns is not None:
        for col in fit_columns:
            if col not in X_df.columns:
                X_df[col] = np.float32(0.0)
        X_df = X_df[fit_columns]
    return X_df.to_numpy(dtype=np.float32), list(X_df.columns)


def attach_baseline_score(df: pd.DataFrame) -> pd.DataFrame:
    """Frozen, transparent Week-4 rule baseline (zero fitted weights, zero future inputs).

    Score combines four observable pre-decision risk components:
      - 0.35 * short-term momentum drop risk (rank of negative within-month + MoM change)
      - 0.30 * visibility stake (percentile rank of log_imp_prev)
      - 0.20 * position vulnerability (striking distance 11-20 & page 3-5, or high volatility)
      - 0.15 * age/maturity exposure (percentile rank of content_age_days)
    """
    out = pd.DataFrame(index=df.index)
    vis = df["log_imp_prev"].rank(pct=True)
    # Falling within-month or falling MoM when prior month exists -> higher risk
    mom_drop = (1.0 - df["imp_within_month_ratio"].clip(0.0, 2.5).rank(pct=True))
    early_drop = np.where(
        df["imp_early_present"] > 0,
        1.0 - df["imp_mom_log_diff"].rank(pct=True),
        0.5,
    )
    pos_vuln = np.where(
        (df["has_pos_prev"] > 0) & (df["avg_pos_prev"] >= 10) & (df["avg_pos_prev"] <= 30),
        1.0,
        np.where((df["has_pos_prev"] > 0) & (df["avg_pos_prev"] < 10), 0.6, 0.3),
    )
    age_risk = df["content_age_days"].rank(pct=True)

    score = (
        0.25 * mom_drop
        + 0.15 * early_drop
        + 0.25 * vis
        + 0.20 * pos_vuln
        + 0.15 * age_risk
    ).clip(0.0, 1.0)
    out["baseline_score"] = score.astype(np.float32)

    # Single primary reason code per page (clear editorial explanation)
    reasons = np.full(len(df), "mature_visible_review", dtype=object)
    reasons = np.where((df["imp_within_month_ratio"] < 0.80) & (df["imp_prev"] >= 500), "in_month_momentum_drop", reasons)
    reasons = np.where((df["imp_early_present"] > 0) & (df["imp_mom_log_diff"] < -0.25) & (reasons == "mature_visible_review"), "mom_visibility_slip", reasons)
    reasons = np.where((df["has_pos_prev"] > 0) & (df["avg_pos_prev"] <= 20) & (df["ctr_prev_pct"] < 0.30) & (df["imp_prev"] >= 500) & (reasons == "mature_visible_review"), "low_ctr_visible_page", reasons)
    reasons = np.where((df["has_pos_prev"] > 0) & (df["avg_pos_prev"] >= 11) & (df["avg_pos_prev"] <= 20) & (reasons == "mature_visible_review"), "striking_distance_watch", reasons)
    reasons = np.where((df["has_word_count"] > 0) & (df["word_count"] < 1200) & (df["imp_prev"] >= 250) & (reasons == "mature_visible_review"), "thin_visible_page", reasons)
    out["baseline_reason"] = reasons

    # Action mapping from reason code
    action_map = {
        "in_month_momentum_drop": "refresh",
        "mom_visibility_slip": "refresh",
        "low_ctr_visible_page": "refresh_and_review_ctr",
        "striking_distance_watch": "expand_and_refresh",
        "thin_visible_page": "expand_and_refresh",
        "mature_visible_review": "monitor",
    }
    out["baseline_action"] = out["baseline_reason"].map(action_map)
    return out
