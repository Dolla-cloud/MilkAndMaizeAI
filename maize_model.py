import os
import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

MAIZE_FILE = "maize_prices.csv"
MODELS_FILE = "maize_models.pkl"
MIN_MARKET_RECORDS = 2


def train_maize_models(filepath: str = MAIZE_FILE, output_path: str = MODELS_FILE) -> dict:
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"'{filepath}' not found. Run the Streamlit app or create '{filepath}' with Date, Market, and Price columns."
        )

    df = pd.read_csv(filepath)
    if df.empty or not {"Date", "Market", "Price"}.issubset(df.columns):
        raise ValueError(
            f"'{filepath}' must be non-empty and include 'Date', 'Market', and 'Price' columns."
        )

    clean = df.copy()
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
    clean["Price"] = pd.to_numeric(clean["Price"], errors="coerce")
    clean = clean.dropna(subset=["Date", "Market", "Price"]).sort_values("Date")

    if clean.empty:
        raise ValueError("No valid maize price rows found after cleaning dates and prices.")

    models = {}

    for market, group in clean.groupby("Market"):
        group = group.sort_values("Date").reset_index(drop=True)
        if len(group) < MIN_MARKET_RECORDS:
            print(f"Skipping '{market}': needs at least {MIN_MARKET_RECORDS} records (found {len(group)}).")
            continue

        start_date = group["Date"].min()
        group["Day"] = (group["Date"] - start_date).dt.days.astype(float)

        X = group[["Day"]]
        y = group["Price"].astype(float)

        # Ridge with mild regularization stabilizes trend slopes on small datasets
        model = Ridge(alpha=10.0)

        if len(group) >= 4:
            test_size = max(1, int(round(len(group) * 0.25)))
            test_size = min(test_size, len(group) - 1)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, shuffle=False
            )
            model.fit(X_train, y_train)
            test_preds = model.predict(X_test)
            mae = mean_absolute_error(y_test, test_preds)
            print(
                f"[{market}] Trained on {len(X_train)} rows, tested on {len(X_test)} rows "
                f"| Test MAE: KSh {mae:,.2f} (warning: small dataset)"
            )
        else:
            model.fit(X, y)
            train_preds = model.predict(X)
            mae = mean_absolute_error(y, train_preds)
            print(
                f"[{market}] Trained on {len(group)} rows (small sample; add more dates for test MAE) "
                f"| Train MAE: KSh {mae:,.2f}"
            )

        models[market] = {
            "model": model,
            "start_date": start_date.strftime("%Y-%m-%d"),
        }

    if not models:
        raise ValueError("No maize models were trained. Add at least 2 price entries per market.")

    joblib.dump(models, output_path)
    print(f"Saved '{output_path}' for markets: {', '.join(models.keys())}")
    return models


if __name__ == "__main__":
    train_maize_models()