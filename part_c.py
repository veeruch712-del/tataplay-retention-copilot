import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    subs_raw = pd.read_csv("data/clean/subscribers.csv")
    plans = pd.read_csv("data/clean/plans.csv")
    subs = subs_raw.merge(plans, on="plan_id", how="left", suffixes=("", "_plan"))
    test_scores = pd.read_csv("outputs/test_scores.csv")

    # =========================================================================
    # TASK 1: K-MEANS CLUSTERING (K = 2..8) ON TENURE, HOURS, MONTHLY RECHARGE
    # =========================================================================
    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(subs[cluster_cols])

    print("=== PART C TASK 1: K-MEANS ELBOW & SILHOUETTE (K=2..8) ===")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"K={k} | Inertia: {km.inertia_:.1f} | Silhouette: {sil:.3f}")

    chosen_k = 4
    km_final = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    subs["cluster_id"] = km_final.fit_predict(X_scaled)

    # =========================================================================
    # TASK 2: PROFILE, LABEL PREMIUM & AT-RISK, MANUAL ASSIGNMENT CHECK
    # =========================================================================
    print("\n=== PART C TASK 2: SEGMENT PROFILES (K=4) ===")
    prof = (
        subs.groupby("cluster_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    premium_cid = int(prof.loc[prof["mean_recharge"].idxmax(), "cluster_id"])
    at_risk_cid = int(prof.loc[prof["churn_rate"].idxmax(), "cluster_id"])
    remaining = [c for c in prof["cluster_id"] if c not in (premium_cid, at_risk_cid)]
    remaining_sorted = sorted(
        remaining, key=lambda c: prof.loc[prof["cluster_id"] == c, "mean_tenure"].values[0], reverse=True
    )

    name_map = {
        premium_cid: "Premium",
        at_risk_cid: "At-Risk",
        remaining_sorted[0]: "Loyal Core",
        remaining_sorted[1]: "Casual Budget",
    }
    subs["segment"] = subs["cluster_id"].map(name_map)
    prof["segment"] = prof["cluster_id"].map(name_map)
    print(
        prof[["cluster_id", "segment", "size", "mean_tenure", "mean_hours", "mean_recharge", "churn_rate"]].to_string(
            index=False
        )
    )

    new_raw = pd.DataFrame([[4, 15.0, 520.0]], columns=cluster_cols)
    new_scaled = scaler.transform(new_raw)[0]
    dists = [float(np.linalg.norm(new_scaled - center)) for center in km_final.cluster_centers_]
    manual_cid = int(np.argmin(dists))
    pred_cid = int(km_final.predict(scaler.transform(new_raw))[0])
    assert manual_cid == pred_cid
    print(f"\nNew subscriber (tenure=4, hours=15, INR 520) distances: {[round(d, 4) for d in dists]}")
    print(f"Manual cluster={manual_cid} ({name_map[manual_cid]}) | predict()={pred_cid} ({name_map[pred_cid]})")

    seg_out = subs[
        [
            "subscriber_id",
            "cluster_id",
            "segment",
            "tenure_months",
            "hours_watched_per_week",
            "monthly_recharge_inr",
            "churned",
        ]
    ]
    seg_out.to_csv("outputs/segments.csv", index=False)
    print(f"Saved outputs/segments.csv ({len(seg_out)} rows)")

    # =========================================================================
    # TASK 3: COLLINEARITY, LINEAR vs RIDGE vs LASSO, AND STABILITY TEST
    # =========================================================================
    print("\n=== PART C TASK 3: COLLINEARITY & SPEND REGRESSION ===")
    exclude_cols = {"subscriber_id", "churned", "closure_request_logged", "next_cycle_recharge_inr", "cluster_id"}
    num_cols = [c for c in subs.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    print(f"Numeric features used: {num_cols}")

    corr_mat = subs[num_cols].corr()
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            r = corr_mat.iloc[i, j]
            if abs(r) > 0.9:
                print(f"Pair > 0.9: {num_cols[i]} & {num_cols[j]} = {r:.3f}")

    spend_df = subs.dropna(subset=["next_cycle_recharge_inr"]).copy()
    X_sp = spend_df[num_cols].fillna(spend_df[num_cols].median())
    y_sp = spend_df["next_cycle_recharge_inr"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_sp, y_sp, test_size=0.20, random_state=42)
    print(f"Spend dataset split: train={len(X_tr)}, test={len(X_te)}")

    sp_scaler = StandardScaler()
    X_tr_s = sp_scaler.fit_transform(X_tr)
    X_te_s = sp_scaler.transform(X_te)

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=10.0)": Ridge(alpha=10.0, random_state=42),
        "Lasso(alpha=1.0)": Lasso(alpha=1.0, random_state=42, max_iter=10000),
    }
    best_ridge = None
    for name, mdl in models.items():
        mdl.fit(X_tr_s, y_tr)
        preds = mdl.predict(X_te_s)
        r2 = r2_score(y_te, preds)
        rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
        mae = float(mean_absolute_error(y_te, preds))
        print(f"{name:20s} -> R2: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f}")
        if "Ridge" in name:
            best_ridge = mdl
        if "Lasso" in name:
            zeroed = [f for f, c in zip(num_cols, mdl.coef_) if abs(c) < 1e-6]
            print(f"Lasso zeroed features: {zeroed}")

    # Task 3b: Stability across five 80% subsamples (population std, ddof=0)
    h_idx = num_cols.index("hours_watched_per_week")
    ols_coefs, ridge_coefs = [], []
    for seed in range(5):
        sub_idx = np.random.RandomState(seed).choice(len(X_tr_s), size=int(0.8 * len(X_tr_s)), replace=False)
        ols_m = LinearRegression().fit(X_tr_s[sub_idx], y_tr.iloc[sub_idx])
        rdg_m = Ridge(alpha=10.0, random_state=42).fit(X_tr_s[sub_idx], y_tr.iloc[sub_idx])
        ols_coefs.append(ols_m.coef_[h_idx])
        ridge_coefs.append(rdg_m.coef_[h_idx])

    print(
        f"Stability (population std, ddof=0) of hours_watched_per_week coef -> "
        f"Linear: {np.std(ols_coefs, ddof=0):.2f} | Ridge: {np.std(ridge_coefs, ddof=0):.2f}"
    )

    joblib.dump({"model": best_ridge, "scaler": sp_scaler, "features": num_cols}, "outputs/spend_model.joblib")

    # =========================================================================
    # TASK 4: REVENUE AT RISK & TOP 15 RETENTION PRIORITY LIST
    # =========================================================================
    print("\n=== PART C TASK 4: REVENUE AT RISK (TOP 15) ===")
    test_merged = test_scores.merge(subs, on="subscriber_id", how="left", suffixes=("", "_sub"))
    if "churned_sub" in test_merged.columns:
        test_merged["churned"] = test_merged["churned_sub"]

    X_test_sp = test_merged[num_cols].fillna(X_tr.median())
    test_merged["predicted_next_recharge_inr"] = best_ridge.predict(sp_scaler.transform(X_test_sp))
    test_merged["revenue_at_risk_inr"] = test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"]

    top15 = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15).copy()
    top15.insert(0, "priority_rank", range(1, 16))
    out_cols = [
        "priority_rank",
        "subscriber_id",
        "segment",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "churned",
    ]
    top15[out_cols].to_csv("outputs/retention_priority.csv", index=False)
    print(f"Saved outputs/retention_priority.csv (15 rows) | Actual churned in top 15: {int(top15['churned'].sum())}/15")
    print(top15[out_cols].to_string(index=False))


if __name__ == "__main__":
    main()
