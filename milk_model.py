import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

MILK_FILE = "milk_records.csv"
MODEL_FILE = "milk_model.pkl"
MIN_RECORDS = 5
MIN_TRAINING_ROWS = 4

SAMPLE_MILK_ROWS = [
    {"Farmer ID": "F001", "Date": "2026-12-01", "Litres": 14.5},
    {"Farmer ID": "F001", "Date": "2026-12-02", "Litres": 15.0},
    {"Farmer ID": "F001", "Date": "2026-12-03", "Litres": 16.0},
    {"Farmer ID": "F002", "Date": "2026-12-01", "Litres": 18.0},
    {"Farmer ID": "F002", "Date": "2026-12-02", "Litres": 17.5},
    {"Farmer ID": "F002", "Date": "2026-12-03", "Litres": 19.0},
    {"Farmer ID": "F003", "Date": "2026-12-01", "Litres": 12.0},
    {"Farmer ID": "F003", "Date": "2026-12-02", "Litres": 13.0},
    {"Farmer ID": "F004", "Date": "2026-12-01", "Litres": 20.0},
    {"Farmer ID": "F004", "Date": "2026-12-02", "Litres": 21.0},
    {"Farmer ID": "F005", "Date": "2026-12-01", "Litres": 16.5},
    {"Farmer ID": "F005", "Date": "2026-12-02", "Litres": 17.0},
]


def ensure_sample_milk_records(filepath: str = MILK_FILE, min_rows: int = MIN_RECORDS) -> pd.DataFrame:
    if not os.path.exists(filepath):
        df = pd.DataFrame(SAMPLE_MILK_ROWS)
        df.to_csv(filepath, index=False)
        print(f"Created '{filepath}' with {len(df)} sample milk records.")
        return df

    df = pd.read_csv(filepath)
    valid = df.copy()
    if {"Date", "Litres"}.issubset(valid.columns):
        valid["Date"] = pd.to_datetime(valid["Date"], errors="coerce")
        valid["Litres"] = pd.to_numeric(valid["Litres"], errors="coerce")
        valid = valid.dropna(subset=["Date", "Litres"])

    if len(valid) < min_rows:
        sample_df = pd.DataFrame(SAMPLE_MILK_ROWS)
        combined = pd.concat([df, sample_df], ignore_index=True)
        combined.to_csv(filepath, index=False)
        print(
            f"Found only {len(valid)} valid milk record(s); added {len(sample_df)} sample rows to '{filepath}'."
        )
        return combined

    return df


def build_lag_dataset(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if df.empty or not {"Farmer ID", "Date", "Litres"}.issubset(df.columns):
        return pd.DataFrame(columns=["Previous_Day", "Two_Days_Before", "Target"])

    clean = df.copy()
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    clean["Litres"] = pd.to_numeric(clean["Litres"], errors="coerce")
    clean = (
        clean.dropna(subset=["Farmer ID", "Date", "Litres"])
        .sort_values(["Farmer ID", "Date"])
    )

    clean["Previous_Day"] = clean.groupby("Farmer ID")["Litres"].shift(1)
    clean["Two_Days_Before"] = clean.groupby("Farmer ID")["Litres"].shift(2)
    per_farmer = clean.dropna(subset=["Previous_Day", "Two_Days_Before", "Litres"])

    for _, row in per_farmer.iterrows():
        rows.append({
            "Previous_Day": float(row["Previous_Day"]),
            "Two_Days_Before": float(row["Two_Days_Before"]),
            "Target": float(row["Litres"]),
        })

    return pd.DataFrame(rows)


def build_fallback_dataset(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.copy()
    ordered["Date"] = pd.to_datetime(ordered["Date"], errors="coerce")
    ordered["Litres"] = pd.to_numeric(ordered["Litres"], errors="coerce")
    ordered = ordered.dropna(subset=["Date", "Litres"]).sort_values("Date")
    values = ordered["Litres"].astype(float).tolist()

    fallback_rows = []
    for i in range(2, len(values)):
        fallback_rows.append({
            "Previous_Day": values[i - 1],
            "Two_Days_Before": values[i - 2],
            "Target": values[i],
        })

    if not fallback_rows and len(values) >= 2:
        avg_val = float(np.mean(values))
        for i in range(1, len(values)):
            fallback_rows.append({
                "Previous_Day": values[i],
                "Two_Days_Before": values[i - 1],
                "Target": avg_val,
            })

    return pd.DataFrame(fallback_rows)


def main() -> None:
    milk_df = ensure_sample_milk_records(MILK_FILE, MIN_RECORDS)

    dataset = build_lag_dataset(milk_df)
    if len(dataset) < MIN_TRAINING_ROWS:
        fallback = build_fallback_dataset(milk_df)
        if not fallback.empty:
            dataset = pd.concat([dataset, fallback], ignore_index=True)

    data = dataset.dropna().copy()
    if len(data) < MIN_TRAINING_ROWS:
        raise ValueError(
            "Not enough historical records to train the model."
        )

    X = data[["Previous_Day", "Two_Days_Before"]]
    y = data["Target"]

    model = LinearRegression()

    if len(data) >= 5:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        print("Milk Prediction Model Trained!")
        print("Mean Absolute Error:", round(float(mae), 2), "litres")
    else:
        model.fit(X, y)
        train_predictions = model.predict(X)
        mae = mean_absolute_error(y, train_predictions)
        print("Milk Prediction Model Trained (small sample size)!")
        print("Training Mean Absolute Error:", round(float(mae), 2), "litres")

    joblib.dump(model, MODEL_FILE)
    print("Model saved successfully!")


if __name__ == "__main__":
    main()