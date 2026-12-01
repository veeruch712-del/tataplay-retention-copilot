import os
import sqlite3
import numpy as np
import pandas as pd


def audit_table(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")
    audit_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(audit_df.to_string())


def main() -> None:
    os.makedirs("data/clean", exist_ok=True)

    # Load raw tables
    plans_raw = pd.read_csv("data/raw/plans.csv")
    subs_raw = pd.read_csv("data/raw/subscribers.csv")
    rech_raw = pd.read_csv("data/raw/recharges.csv")

    # Task 2: Audit raw tables
    audit_table(subs_raw, "subscribers (raw)")
    print(f"Exact duplicate rows: {subs_raw.duplicated().sum()}")
    print(f"Distinct subscriber_id: {subs_raw['subscriber_id'].nunique()}")
    print(f"Ages outside 10..100: {((subs_raw['age'] < 10) | (subs_raw['age'] > 100)).sum()}")
    print(f"Unique city spellings: {subs_raw['city'].nunique(dropna=True)}")
    print(f"Unique auto_renew spellings: {subs_raw['auto_renew'].nunique(dropna=True)}")

    audit_table(rech_raw, "recharges (raw)")
    print(f"Exact duplicate rows: {rech_raw.duplicated().sum()}")
    print(f"Distinct recharge_id: {rech_raw['recharge_id'].nunique()}")
    numeric_amt = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    print(f"Non-numeric amounts: {numeric_amt.isna().sum()}")
    print(f"Unique status spellings: {rech_raw['status'].nunique(dropna=True)}")

    # Task 3: Clean subscribers (do NOT fill missing values)
    subs = subs_raw.drop_duplicates().copy()

    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }
    subs["city"] = subs["city"].str.strip().str.lower().map(city_map)

    auto_map = {
        "yes": "Yes",
        "y": "Yes",
        "true": "Yes",
        "1": "Yes",
        "no": "No",
        "n": "No",
        "false": "No",
        "0": "No",
    }
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)

    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan

    # Task 4: Clean recharges (do NOT fill missing values)
    valid_ids = set(subs["subscriber_id"])
    unknown_mask = ~rech_raw["subscriber_id"].isin(valid_ids)
    print(f"Unknown subscriber rows in recharges_raw: {unknown_mask.sum()}")

    rech = rech_raw.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(valid_ids)].copy()

    rech["status"] = rech["status"].str.strip().str.lower()

    parsed_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_amt_mask = parsed_amt.isna() & rech["amount_inr"].notna()
    sub_monthly_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rebuilt_vals = rech.loc[bad_amt_mask, "subscriber_id"].map(sub_monthly_map)
    rebuilt_count = rebuilt_vals.notna().sum()
    parsed_amt.loc[bad_amt_mask] = rebuilt_vals
    rech["amount_inr"] = parsed_amt

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], format="mixed").dt.strftime("%Y-%m-%d")

    # Verification checks
    print("\n=== CLEAN CHECKS ===")
    print(f"Clean subscribers rows: {len(subs)}")
    print("City counts:\n", subs["city"].value_counts().to_dict())
    print("Auto-renew counts:\n", subs["auto_renew"].value_counts().to_dict())
    print(f"Churned: {subs['churned'].sum()} ({subs['churned'].mean() * 100:.2f}%)")
    print(f"Clean recharges rows: {len(rech)}")
    print(f"Rebuilt text amounts: {rebuilt_count}")
    print("Status counts:\n", rech["status"].value_counts().to_dict())
    total_success = rech.loc[rech["status"] == "success", "amount_inr"].sum()
    print(f"Total successful recharge amount: INR {total_success:,.0f}")

    # Task 5: Save clean CSVs and SQLite DB
    plans_clean = plans_raw.copy()
    subs.to_csv("data/clean/subscribers.csv", index=False)
    rech.to_csv("data/clean/recharges.csv", index=False)
    plans_clean.to_csv("data/clean/plans.csv", index=False)

    db_path = "data/tataplay.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    subs.to_sql("subscribers", conn, index=False)
    rech.to_sql("recharges", conn, index=False)
    plans_clean.to_sql("plans", conn, index=False)

    with open("sql/queries.sql", "r", encoding="utf-8") as f:
        raw_sql = f.read()

    queries = [q.strip() for q in raw_sql.split(";") if q.strip()]
    print("\n=== SQL QUERY RESULTS ===")
    for idx, query in enumerate(queries, start=1):
        res = pd.read_sql_query(query, conn)
        print(f"\n--- Q{idx} ({len(res)} rows) ---")
        if idx == 1:
            print(res.to_string(index=False))
            # Confirm top row with pandas
            merged = (
                rech[rech["status"] == "success"]
                .merge(subs, on="subscriber_id")
                .merge(plans_clean, on="plan_id")
            )
            prem = merged[merged["plan_name"] == "Premium"]
            print(
                f"Pandas check Premium: sum={prem['amount_inr'].sum():.0f}, "
                f"avg={prem['amount_inr'].mean():.2f}, subs={prem['subscriber_id'].nunique()}"
            )
        elif idx == 2:
            print(f"Total never recharged: {len(res)}, with tenure == 0: {(res['tenure_months'] == 0).sum()}")
        elif idx == 3:
            r1 = res[res["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
            print("Rank-1 counts per city:", r1)
        elif idx == 4:
            print(res.to_string(index=False))

    conn.close()


if __name__ == "__main__":
    main()