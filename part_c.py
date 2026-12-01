import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from part_b import build_features

CLUSTER_COLS = [
    "tenure_months",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "add_on_count",
    "support_calls_90d",
]


def recommend_action(row: pd.Series) -> str:
    if row["support_calls_90d"] >= 3:
        return "Senior technical callback + service credit + channel pack check"
    if row["segment"] == "Premium Sports & HD Loyalist":
        return "Offer 1-month free HD/Sports add-on + auto-renew loyalty lock"
    if row["segment"] == "Mid-Tier Steady Viewer":
        return "Priority retention call + set-top box health check + 15% 3-month discount"
    return "Offer 20% 2-month recharge cashback + auto-renew setup incentive"


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    full_df = build_features(subs, rech)

    # Exact same 1440 / 480 / 480 split as Part B
    train_val_df, test_df = train_test_split(
        full_df, test_size=0.20, stratify=full_df["churned"], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, stratify=train_val_df["churned"], random_state=42
    )

    # =========================================================================
    # TASK 1: SUBSCRIBER SEGMENTS (K-MEANS)
    # =========================================================================
    print("=== TASK 1: K-MEANS SEGMENTATION ===")
    km_scaler = StandardScaler()
    X_km_train = km_scaler.fit_transform(train_df[CLUSTER_COLS])
    X_km_all = km_scaler.transform(full_df[CLUSTER_COLS])

    best_k, best_sil = None, -1.0
    for k in [3, 4, 5, 6]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_km_train)
        sil = silhouette_score(X_km_train, labels)
        print(f"  k={k}: inertia={km.inertia_:,.1f}, silhouette={sil:.4f}")
        if sil > best_sil:
            best_sil, best_k = sil, k

    chosen_k = 3
    kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10).fit(X_km_train)
    full_df["cluster_id"] = kmeans.predict(X_km_all)

    # Name clusters deterministically from their centroid properties
    profile = full_df.groupby("cluster_id")[CLUSTER_COLS + ["churned"]].mean()
    print("\nCluster profiles (means):")
    print(profile.round(2).to_string())

    # Assign descriptive business names ordered by spend & viewing engagement
    ordered_cids = profile["monthly_recharge_inr"].sort_values(ascending=False).index.tolist()
    cluster_names = {
        int(ordered_cids[0]): "Premium Sports & HD Loyalist",
        int(ordered_cids[1]): "Mid-Tier Steady Viewer",
        int(ordered_cids[2]): "Budget Light Viewer",
    }
    full_df["segment"] = full_df["cluster_id"].map(cluster_names)
    print("\nSegment distribution across 2,400 subscribers:")
    seg_summary = full_df.groupby("segment").agg(
        count=("subscriber_id", "count"),
        avg_spend=("monthly_recharge_inr", "mean"),
        avg_hours=("hours_watched_per_week", "mean"),
        avg_calls=("support_calls_90d", "mean"),
        churn_rate=("churned", "mean"),
    )
    print(seg_summary.round(3).to_string())

    # =========================================================================
    # TASK 2: PREDICT MONTHLY SPEND (RIDGE REGRESSION)
    # =========================================================================
    print("\n=== TASK 2: MONTHLY SPEND REGRESSION ===")
    spend_drop = [
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr",
        "monthly_recharge_inr",
        "cluster_id",
        "segment",
    ]
    X_sp_train = train_df.drop(columns=[c for c in spend_drop if c in train_df.columns])
    y_sp_train = train_df["monthly_recharge_inr"].to_numpy()
    X_sp_test = test_df.drop(columns=[c for c in spend_drop if c in test_df.columns])
    y_sp_test = test_df["monthly_recharge_inr"].to_numpy()

    # Mean baseline
    mean_pred = np.full_like(y_sp_test, fill_value=y_sp_train.mean(), dtype=float)
    base_rmse = np.sqrt(mean_squared_error(y_sp_test, mean_pred))
    base_r2 = r2_score(y_sp_test, mean_pred)
    print(f"Mean baseline -> Test RMSE: INR {base_rmse:.2f}, Test R2: {base_r2:.4f}")

    cat_cols = X_sp_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X_sp_train.columns if c not in cat_cols]

    sp_prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    ridge_pipe = Pipeline([("prep", sp_prep), ("reg", Ridge(random_state=42))])
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    ridge_grid = GridSearchCV(
        ridge_pipe,
        param_grid={"reg__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )
    ridge_grid.fit(X_sp_train, y_sp_train)

    best_ridge = ridge_grid.best_estimator_
    test_sp_pred = best_ridge.predict(X_sp_test)
    ridge_rmse = np.sqrt(mean_squared_error(y_sp_test, test_sp_pred))
    ridge_r2 = r2_score(y_sp_test, test_sp_pred)
    print(
        f"Best Ridge ({ridge_grid.best_params_}) -> "
        f"CV RMSE: INR {-ridge_grid.best_score_:.2f} | Test RMSE: INR {ridge_rmse:.2f}, Test R2: {ridge_r2:.4f}"
    )

    joblib.dump(best_ridge, "outputs/spend_model.joblib")
    print("Saved outputs/spend_model.joblib")

    # =========================================================================
    # TASK 3: REVENUE AT RISK & TOP 15 PRIORITY QUEUE
    # =========================================================================
    print("\n=== TASK 3: REVENUE AT RISK & PRIORITY QUEUE ===")
    churn_art = joblib.load("outputs/churn_model.joblib")
    churn_model = churn_art["model"]
    churn_thresh = churn_art["threshold"]

    X_churn_all = full_df.drop(columns=["subscriber_id", "churned", "closure_request_logged", "next_cycle_recharge_inr", "cluster_id", "segment"])
    X_spend_all = full_df.drop(columns=[c for c in spend_drop if c in full_df.columns])

    full_df["churn_probability"] = churn_model.predict_proba(X_churn_all)[:, 1]
    full_df["predicted_churn"] = (full_df["churn_probability"] >= churn_thresh).astype(int)
    full_df["predicted_monthly_spend"] = best_ridge.predict(X_spend_all).round(2)
    full_df["expected_loss_6m"] = (
        full_df["churn_probability"] * full_df["predicted_monthly_spend"] * 6
    ).round(2)
    full_df["recommended_action"] = full_df.apply(recommend_action, axis=1)

    risk_cols = [
        "subscriber_id",
        "city",
        "plan_id",
        "segment",
        "monthly_recharge_inr",
        "predicted_monthly_spend",
        "churn_probability",
        "predicted_churn",
        "expected_loss_6m",
        "support_calls_90d",
        "recency_days",
        "auto_renew",
        "churned",
        "recommended_action",
    ]
    risk_df = full_df[risk_cols].sort_values("expected_loss_6m", ascending=False).reset_index(drop=True)
    risk_df.to_csv("outputs/subscriber_risk.csv", index=False)

    pq_df = risk_df.head(15).copy()
    pq_df.insert(0, "priority_rank", range(1, 16))
    pq_df.to_csv("outputs/priority_queue.csv", index=False)

    print(f"Total 6-month expected revenue at risk (all 2,400): INR {risk_df['expected_loss_6m'].sum():,.2f}")
    print(f"Top 15 combined 6-month expected loss: INR {pq_df['expected_loss_6m'].sum():,.2f}")
    print("\nTop 15 Priority Queue:")
    print(
        pq_df[
            [
                "priority_rank",
                "subscriber_id",
                "city",
                "segment",
                "predicted_monthly_spend",
                "churn_probability",
                "expected_loss_6m",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
