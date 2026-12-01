import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

LEAKAGE_COLS = ["closure_request_logged", "next_cycle_recharge_inr"]
ID_COL = "subscriber_id"
TARGET_COL = "churned"
REF_DATE = pd.Timestamp("2026-03-31")


def build_features(subscribers_df: pd.DataFrame, recharges_df: pd.DataFrame) -> pd.DataFrame:
    """Add n_success_6m, n_failed_6m, and recency_days as of 2026-03-31."""
    df = subscribers_df.copy()
    rech = recharges_df.copy()
    rech["recharge_date_dt"] = pd.to_datetime(rech["recharge_date"])

    # Observation window: 6 months ending 2026-03-31 (2025-10-01 to 2026-03-31)
    win = rech[
        (rech["recharge_date_dt"] >= pd.Timestamp("2025-10-01"))
        & (rech["recharge_date_dt"] <= REF_DATE)
    ]

    succ = win[win["status"] == "success"]
    fail = win[win["status"] == "failed"]

    n_succ = succ.groupby("subscriber_id")["recharge_id"].count().rename("n_success_6m")
    n_fail = fail.groupby("subscriber_id")["recharge_id"].count().rename("n_failed_6m")
    last_succ = succ.groupby("subscriber_id")["recharge_date_dt"].max()
    recency = (REF_DATE - last_succ).dt.days.rename("recency_days")

    df = df.merge(n_succ, on="subscriber_id", how="left")
    df = df.merge(n_fail, on="subscriber_id", how="left")
    df = df.merge(recency, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    # recency_days stays NaN for the 76 subscribers with no successful recharge
    return df


def make_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X_sample.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X_sample.columns if c not in cat_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def compute_cost(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return 1200 * fn + 300 * fp


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")

    print("=== TASK 1: CLASS BALANCE ===")
    print(f"Churned: {subs[TARGET_COL].sum()} of {len(subs)} ({subs[TARGET_COL].mean() * 100:.2f}%)")

    # Task 2: Feature engineering & stratified split (1440 / 480 / 480)
    full_df = build_features(subs, rech)
    print("\n=== TASK 2: FEATURES & SPLIT ===")
    print(f"Missing recency_days count: {full_df['recency_days'].isna().sum()}")

    train_val_df, test_df = train_test_split(
        full_df, test_size=0.20, stratify=full_df[TARGET_COL], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, stratify=train_val_df[TARGET_COL], random_state=42
    )
    print(
        f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | "
        f"Churners: train={train_df[TARGET_COL].sum()}, val={val_df[TARGET_COL].sum()}, test={test_df[TARGET_COL].sum()}"
    )

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    # Task 2b: Prove leakage
    print("\n=== TASK 2B: LEAKAGE EXPERIMENT ===")
    drop_clean = [ID_COL, TARGET_COL] + LEAKAGE_COLS
    drop_leak = [ID_COL, TARGET_COL]

    for label, drop_cols in [("WITH leakage", drop_leak), ("WITHOUT leakage", drop_clean)]:
        X_tr = train_df.drop(columns=drop_cols)
        X_va = val_df.drop(columns=drop_cols)
        pipe = Pipeline([
            ("prep", make_preprocessor(X_tr)),
            ("rf", RandomForestClassifier(random_state=42)),
        ])
        pipe.fit(X_tr, y_train)
        preds = pipe.predict(X_va)
        print(f"{label}: val accuracy={accuracy_score(y_val, preds):.3f}, val F1={f1_score(y_val, preds):.3f}")

    # Task 3: Preprocess (fit on training rows only)
    X_train = train_df.drop(columns=drop_clean)
    X_val = val_df.drop(columns=drop_clean)
    X_test = test_df.drop(columns=drop_clean)

    prep = make_preprocessor(X_train)
    X_train_t = prep.fit_transform(X_train)
    X_val_t = prep.transform(X_val)
    X_test_t = prep.transform(X_test)

    num_cols = prep.transformers_[0][2]
    age_idx = num_cols.index("age")
    median_age = prep.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    print("\n=== TASK 3: PREPROCESSING ===")
    print(f"Transformed columns: {X_train_t.shape[1]}, Median age (train): {median_age:.1f}")

    # Task 4: Baselines and tree depth sweep
    print("\n=== TASK 4: BASELINES & DEPTH SWEEP ===")
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train_t, y_train)
    print(f"Majority baseline val accuracy: {accuracy_score(y_val, dummy.predict(X_val_t)):.3f}")

    lr_base = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_t, y_train)
    print(f"Default Logistic Regression val F1: {f1_score(y_val, lr_base.predict(X_val_t)):.3f}")

    dt_unres = DecisionTreeClassifier(random_state=42).fit(X_train_t, y_train)
    print(
        f"Unrestricted Tree: train acc={accuracy_score(y_train, dt_unres.predict(X_train_t)):.3f}, "
        f"val F1={f1_score(y_val, dt_unres.predict(X_val_t)):.3f}"
    )

    rf_base = RandomForestClassifier(random_state=42).fit(X_train_t, y_train)
    print(f"Default Random Forest val F1: {f1_score(y_val, rf_base.predict(X_val_t)):.3f}")

    print("Depth sweep (1..10):")
    for d in range(1, 11):
        dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train_t, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train_t))
        va_f1 = f1_score(y_val, dt.predict(X_val_t))
        print(f"  depth={d:2d}: train_acc={tr_acc:.3f}, val_F1={va_f1:.3f}")

    # Task 5: Tune with 5-fold StratifiedKFold on training rows only
    print("\n=== TASK 5: GRID SEARCH (5-FOLD CV ON TRAIN ONLY) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor(X_train)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"Best LR: {lr_grid.best_params_}, "
        f"CV F1={lr_grid.best_score_:.3f} (std {lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor(X_train)), ("clf", RandomForestClassifier(random_state=42))]),
        param_grid={
            "clf__max_depth": [4, 6, 8, 10, None],
            "clf__max_features": ["sqrt", 5, 10],
            "clf__n_estimators": [50, 100, 200],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    print(
        f"Best RF: {rf_grid.best_params_}, "
        f"CV F1={rf_grid.best_score_:.3f} (std {rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    # Task 6: Threshold by cost on validation, then test once
    print("\n=== TASK 6: VALIDATION THRESHOLD & SINGLE TEST ===")
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    best_models = {"Random Forest": rf_grid.best_estimator_, "Logistic Regression": lr_grid.best_estimator_}
    val_choices = {}

    for name, model in best_models.items():
        val_probs = model.predict_proba(X_val)[:, 1]
        best_t, best_c = 0.50, float("inf")
        for t in thresholds:
            c = compute_cost(y_val, (val_probs >= t).astype(int))
            if c < best_c:
                best_c, best_t = c, float(t)
        val_choices[name] = (best_t, best_c)
        print(f"{name} -> best val threshold={best_t:.2f}, min val cost=INR {best_c:,}")

    print("\n--- Test Set Evaluation (Run Once) ---")
    no_action_cost = compute_cost(y_test, np.zeros_like(y_test))
    offer_all_cost = compute_cost(y_test, np.ones_like(y_test))
    print(f"No action test cost: INR {no_action_cost:,} | Offer everybody test cost: INR {offer_all_cost:,}")

    for name, model in best_models.items():
        t_opt, _ = val_choices[name]
        test_probs = model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= t_opt).astype(int)
        rec = recall_score(y_test, test_preds)
        f1 = f1_score(y_test, test_preds)
        cost = compute_cost(y_test, test_preds)
        print(f"{name} (t={t_opt:.2f}): Recall={rec:.3f}, F1={f1:.3f}, Cost=INR {cost:,}")

    # Select winning model based on lowest validation cost
    winner_name = min(val_choices, key=lambda k: val_choices[k][1])
    winner_model = best_models[winner_name]
    winner_thresh = val_choices[winner_name][0]
    print(f"\nSelected model (lowest validation cost): {winner_name} at threshold {winner_thresh:.2f}")

    # Task 7: Explain, save with joblib, reload check, export test_scores.csv
    print("\n=== TASK 7: FEATURE IMPORTANCES, COEFFICIENTS & EXPORT ===")
    feat_names = rf_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    rf_imps = pd.Series(rf_grid.best_estimator_.named_steps["clf"].feature_importances_, index=feat_names)
    print("Top 5 RF features:")
    for feat, val in rf_imps.sort_values(ascending=False).head(5).items():
        print(f"  {feat}: {val:.4f}")

    lr_coefs = pd.Series(lr_grid.best_estimator_.named_steps["clf"].coef_[0], index=feat_names)
    print("Top LR coefficients (by magnitude):")
    for feat, val in lr_coefs.reindex(lr_coefs.abs().sort_values(ascending=False).index).head(6).items():
        print(f"  {feat}: {val:+.4f}")

    artifact = {"model": winner_model, "threshold": winner_thresh, "model_name": winner_name}
    model_path = "outputs/churn_model.joblib"
    joblib.dump(artifact, model_path)

    reloaded = joblib.load(model_path)
    orig_probs = winner_model.predict_proba(X_test)[:, 1]
    reload_probs = reloaded["model"].predict_proba(X_test)[:, 1]
    assert np.allclose(orig_probs, reload_probs), "Reloaded predictions do not match!"
    print(f"Saved and verified {model_path} (predictions match identically).")

    scores_out = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].values,
        "churn_probability": orig_probs,
        "predicted_churn": (orig_probs >= winner_thresh).astype(int),
        "actual_churn": y_test,
    })
    scores_out.to_csv("outputs/test_scores.csv", index=False)
    print(f"Saved outputs/test_scores.csv ({len(scores_out)} rows).")


if __name__ == "__main__":
    main()