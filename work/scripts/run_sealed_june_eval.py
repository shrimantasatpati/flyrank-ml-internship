"""One-shot blind sealed-holdout evaluation on Cohort C (Apr+May -> Jun 2026).

Locked design (chosen strictly on Cohorts A & B BEFORE inspecting June 2026):
  - Training set: Cohort A (Feb+Mar -> Apr 2026) + Cohort B (Mar+Apr -> May 2026)
  - Sealed test set: Cohort C (Apr+May -> Jun 2026, NEVER used for tuning or feature selection)
  - Final model: 16 portable behavioral-only signals (drops static client-fingerprinting metadata)
    with RandomForestClassifier (n_estimators=100, max_depth=10, min_samples_leaf=100) and
    LogisticRegression companion, benchmarked against the frozen ML-07 baseline rule.

Writes committed receipt: work/outputs/sealed_june_2026_results.json
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "work/scripts")
import warehouse_utils as wu


def main() -> None:
    # Build development training cohorts (April & May outcomes ONLY)
    cohort_a = wu.build_cohort_df("2026-02", "2026-03", "2026-04", min_imp_prev=100, min_age_days=30)
    cohort_b = wu.build_cohort_df("2026-03", "2026-04", "2026-05", min_imp_prev=100, min_age_days=30)

    train_df = pd.concat([cohort_a, cohort_b], ignore_index=True)
    X_tr = train_df[wu.PORTABLE_NUM_FEATURES].to_numpy(dtype=np.float32)
    y_tr = train_df["y_decline_20pct"].to_numpy()

    # Build sealed Cohort C ONCE blind (June 2026 outcomes)
    cohort_c = wu.build_cohort_df("2026-04", "2026-05", "2026-06", min_imp_prev=100, min_age_days=30)
    X_c = cohort_c[wu.PORTABLE_NUM_FEATURES].to_numpy(dtype=np.float32)
    y_c = cohort_c["y_decline_20pct"].to_numpy()

    base_c = wu.attach_baseline_score(cohort_c)["baseline_score"].to_numpy()

    models = {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "LogisticRegression (16 portable)": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=wu.SEED)),
        ]),
        "RandomForest (16 portable)": RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_leaf=100, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=1, random_state=wu.SEED,
        ),
    }

    rows = [{
        "model": "Baseline Rule (ML-07 frozen)",
        "base_rate": round(float(y_c.mean()), 4),
        "precision_at_20": round(wu.precision_at_k(y_c, base_c, 20), 4),
        "precision_at_50": round(wu.precision_at_k(y_c, base_c, 50), 4),
        "precision_at_100": round(wu.precision_at_k(y_c, base_c, 100), 4),
        "precision_at_500": round(wu.precision_at_k(y_c, base_c, 500), 4),
        "roc_auc": round(float(roc_auc_score(y_c, base_c)), 4),
        "avg_precision": round(float(average_precision_score(y_c, base_c)), 4),
    }]

    for name, model in models.items():
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_c)[:, 1]
        rows.append({
            "model": name,
            "base_rate": round(float(y_c.mean()), 4),
            "precision_at_20": round(wu.precision_at_k(y_c, probs, 20), 4),
            "precision_at_50": round(wu.precision_at_k(y_c, probs, 50), 4),
            "precision_at_100": round(wu.precision_at_k(y_c, probs, 100), 4),
            "precision_at_500": round(wu.precision_at_k(y_c, probs, 500), 4),
            "roc_auc": round(float(roc_auc_score(y_c, probs)), 4),
            "avg_precision": round(float(average_precision_score(y_c, probs)), 4),
        })

    unseen_clients = len(set(cohort_c["client_hash_id"].unique()) - set(train_df["client_hash_id"].unique()))
    payload = {
        "protocol": "Evaluated ONCE blind after locking 16 portable behavioral features on Cohorts A & B",
        "train_cohorts": "Cohort A (Feb+Mar->Apr) + Cohort B (Mar+Apr->May)",
        "train_rows": int(len(train_df)),
        "train_clients": int(train_df["client_hash_id"].nunique()),
        "sealed_cohort": "Cohort C (Apr+May->Jun 2026)",
        "sealed_rows": int(len(cohort_c)),
        "sealed_clients": int(cohort_c["client_hash_id"].nunique()),
        "sealed_unseen_clients": int(unseen_clients),
        "sealed_base_rate": round(float(y_c.mean()), 4),
        "sealed_missing_target_rows": int((cohort_c["imp_target"] == 0).sum()),
        "features": wu.PORTABLE_NUM_FEATURES,
        "seed": wu.SEED,
        "results": rows,
    }
    out_path = wu.OUT_DIR / "sealed_june_2026_results.json"
    wu.write_json(out_path, payload)
    print(f"Sealed Cohort C: n={len(cohort_c):,}, clients={cohort_c['client_hash_id'].nunique()} ({unseen_clients} unseen), base_rate={y_c.mean():.4f}")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote receipt: {out_path}")


if __name__ == "__main__":
    main()
