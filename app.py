import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# APPLICATION CONFIGURATION
st.set_page_config(
    page_title="Milk and MaizeAI",
    page_icon="🥛",
    layout="wide",
)

# DATA FILES
FARMERS_FILE = "farmers.csv"
MILK_FILE = "milk_records.csv"
MAIZE_FILE = "maize_prices.csv"
MIN_MILK_RECORDS = 5


def ensure_csv(
    filepath: str,
    columns: list[str],
    sample_rows: list[dict] | None = None,
) -> None:
    if not os.path.exists(filepath):
        df = pd.DataFrame(sample_rows if sample_rows else [], columns=columns)
        df.to_csv(filepath, index=False)


# CREATE DATA FILES IF THEY DO NOT EXIST
ensure_csv(
    FARMERS_FILE,
    ["Farmer ID", "Name", "Location"],
    sample_rows=[
        {"Farmer ID": "F001", "Name": "Grace Wanjiku", "Location": "Kiambu"},
        {"Farmer ID": "F002", "Name": "Peter Kiprop", "Location": "Eldoret"},
        {"Farmer ID": "F003", "Name": "Mary Akinyi", "Location": "Kisumu"},
        {"Farmer ID": "F004", "Name": "Samuel Mwangi", "Location": "Nyeri"},
        {"Farmer ID": "F005", "Name": "Jane Muthoni", "Location": "Nakuru"},
    ],
)
ensure_csv(MILK_FILE, ["Farmer ID", "Date", "Litres"])
ensure_csv(
    MAIZE_FILE,
    ["Date", "Market", "Price"],
    sample_rows=[
        {"Date": "2026-12-01", "Market": "Eldoret", "Price": 3600},
        {"Date": "2026-12-01", "Market": "Kitale", "Price": 3550},
        {"Date": "2026-12-01", "Market": "Nakuru", "Price": 3850},
        {"Date": "2026-12-08", "Market": "Eldoret", "Price": 3750},
        {"Date": "2026-12-08", "Market": "Kitale", "Price": 3700},
        {"Date": "2026-12-08", "Market": "Nakuru", "Price": 4050},
    ],
)


def next_farmer_id(df: pd.DataFrame) -> str:
    if df.empty or "Farmer ID" not in df.columns:
        return "F001"
    nums = (
        df["Farmer ID"]
        .astype(str)
        .str.extract(r"(\d+)")[0]
        .dropna()
        .astype(int)
    )
    next_num = (nums.max() + 1) if not nums.empty else 1
    return f"F{next_num:03d}"


def load_csv_safe(filepath: str, columns: list[str]) -> pd.DataFrame:
    ensure_csv(filepath, columns)
    df = pd.read_csv(filepath)
    for col in columns:
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    return df[columns]


# LOAD DATA
farmers = load_csv_safe(FARMERS_FILE, ["Farmer ID", "Name", "Location"])
milk = load_csv_safe(MILK_FILE, ["Farmer ID", "Date", "Litres"])
maize = load_csv_safe(MAIZE_FILE, ["Date", "Market", "Price"])

if not milk.empty:
    milk["Litres"] = pd.to_numeric(milk["Litres"], errors="coerce")
    milk["Date"] = pd.to_datetime(milk["Date"], errors="coerce").dt.strftime("%Y-%m-%d")

if not maize.empty:
    maize["Date"] = pd.to_datetime(maize["Date"], errors="coerce")
    maize["Price"] = pd.to_numeric(maize["Price"], errors="coerce")
    maize = maize.dropna(subset=["Date", "Price"]).copy()
    maize["Date_str"] = maize["Date"].dt.strftime("%Y-%m-%d")

# TITLE
st.title("Milk and MaizeAI")
st.subheader("AI-Based Agricultural Prediction System")

st.write(
    "A simple agricultural platform for recording "
    "milk production and analysing maize market prices."
)

# DASHBOARD STATISTICS
col1, col2, col3 = st.columns(3)

col1.metric("Registered Farmers", len(farmers))

total_litres = milk["Litres"].sum() if not milk.empty else 0.0
col2.metric("Total Milk Recorded", f"{total_litres:,.1f} L")

col3.metric("Milk Records", len(milk))

st.divider()

# NAVIGATION
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dashboard",
    "Register Farmer",
    "Record Milk",
    "Maize Price Analysis",
    "AI Prediction",
])

# DASHBOARD
with tab1:
    st.header("Milk Production Overview")

    milk_valid = milk.dropna(subset=["Date", "Litres"]).copy()
    if not milk_valid.empty:
        milk_valid["Date_dt"] = pd.to_datetime(milk_valid["Date"], errors="coerce")
        milk_valid = milk_valid.dropna(subset=["Date_dt"])

        daily_milk = (
            milk_valid.groupby("Date_dt", as_index=False)["Litres"]
            .sum()
            .sort_values("Date_dt")
        )

        fig = px.line(
            daily_milk,
            x="Date_dt",
            y="Litres",
            markers=True,
            title="Daily Milk Production",
            labels={"Date_dt": "Date", "Litres": "Litres"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recent Milk Records")
        st.dataframe(milk_valid[["Farmer ID", "Date", "Litres"]].tail(10), use_container_width=True)
    else:
        st.info("No milk records available yet. Record milk to see your chart.")

    st.subheader("Registered Farmers")
    if not farmers.empty:
        st.dataframe(farmers, use_container_width=True)
    else:
        st.info("No farmers registered yet.")

# FARMER REGISTRATION
with tab2:
    st.header("Register a Farmer")

    with st.form("farmer_form"):
        name = st.text_input("Farmer's Full Name")
        location = st.text_input("Farmer's Location")
        submitted = st.form_submit_button("Register Farmer")

        if submitted:
            if name.strip() and location.strip():
                current_farmers = load_csv_safe(FARMERS_FILE, ["Farmer ID", "Name", "Location"])
                farmer_id = next_farmer_id(current_farmers)

                new_farmer = pd.DataFrame([{
                    "Farmer ID": farmer_id,
                    "Name": name.strip(),
                    "Location": location.strip(),
                }])

                updated_farmers = pd.concat(
                    [current_farmers, new_farmer],
                    ignore_index=True,
                )
                updated_farmers.to_csv(FARMERS_FILE, index=False)

                st.success(f"Farmer registered successfully! ID: {farmer_id}")
                st.rerun()
            else:
                st.error("Please enter the farmer's name and location.")

# MILK RECORDING
with tab3:
    st.header("Record Daily Milk Production")

    current_farmers = load_csv_safe(FARMERS_FILE, ["Farmer ID", "Name", "Location"])

    if not current_farmers.empty:
        farmer_ids = current_farmers["Farmer ID"].tolist()

        farmer_id = st.selectbox(
            "Select Farmer",
            farmer_ids,
            format_func=lambda x: (
                current_farmers.loc[
                    current_farmers["Farmer ID"] == x, "Name"
                ].iloc[0]
            ),
        )

        record_date = st.date_input("Recording Date")

        litres = st.number_input(
            "Milk Produced (Litres)",
            min_value=0.1,
            step=0.5,
        )

        if st.button("Save Milk Record"):
            current_milk = load_csv_safe(MILK_FILE, ["Farmer ID", "Date", "Litres"])

            new_record = pd.DataFrame([{
                "Farmer ID": farmer_id,
                "Date": record_date.strftime("%Y-%m-%d"),
                "Litres": float(litres),
            }])

            updated_milk = pd.concat(
                [current_milk, new_record],
                ignore_index=True,
            )
            updated_milk.to_csv(MILK_FILE, index=False)

            st.success("Milk production record saved successfully!")
            st.rerun()
    else:
        st.warning("Please register a farmer before recording milk.")

# MAIZE PRICE ANALYSIS
with tab4:
    st.header("Maize Market Price Analysis")

    target_markets = ["Eldoret", "Kitale", "Nakuru"]
    maize_tab4 = load_csv_safe(MAIZE_FILE, ["Date", "Market", "Price"])

    if not maize_tab4.empty:
        maize_tab4["Date"] = pd.to_datetime(maize_tab4["Date"], errors="coerce")
        maize_tab4["Price"] = pd.to_numeric(maize_tab4["Price"], errors="coerce")
        maize_tab4 = (
            maize_tab4.dropna(subset=["Date", "Market", "Price"])
            .loc[lambda d: d["Market"].isin(target_markets)]
            .sort_values("Date")
            .copy()
        )

    if not maize_tab4.empty:
        st.subheader("Maize Price Comparison Graph (Eldoret, Kitale & Nakuru)")

        fig = px.line(
            maize_tab4,
            x="Date",
            y="Price",
            color="Market",
            markers=True,
            title="Maize Price Comparison: Eldoret, Kitale & Nakuru",
            labels={"Price": "Price (KSh)"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recorded Market Prices")
        display_df = maize_tab4.copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(display_df[["Date", "Market", "Price"]], use_container_width=True)

        highest_recorded = maize_tab4.loc[maize_tab4["Price"].idxmax()]
        st.success(
            f"Market with the highest recorded price: "
            f"{highest_recorded['Market']} – "
            f"KSh {highest_recorded['Price']:,.0f} "
            f"({highest_recorded['Date'].strftime('%Y-%m-%d')})"
        )
    else:
        st.info(
            "No maize price records available yet for Eldoret, Kitale, or Nakuru. "
            "Delete `maize_prices.csv` to re-seed sample rows or add entries to `maize_prices.csv`."
        )


# AI PREDICTION
with tab5:
    st.header("🤖 Milk and MaizeAI Predictions")

    st.write(
        "Use historical agricultural data to generate "
        "milk production and maize price forecasts."
    )

    # MILK PREDICTION
    st.subheader("🥛 Milk Production Forecast")

    if os.path.exists("milk_model.pkl"):
        milk_data = load_csv_safe(MILK_FILE, ["Farmer ID", "Date", "Litres"])
        farmers_data = load_csv_safe(FARMERS_FILE, ["Farmer ID", "Name", "Location"])

        if not milk_data.empty and not farmers_data.empty:
            farmer_ids = farmers_data["Farmer ID"].tolist()

            selected_farmer = st.selectbox(
                "Select Farmer for Prediction",
                farmer_ids,
                format_func=lambda x: farmers_data.loc[
                    farmers_data["Farmer ID"] == x,
                    "Name",
                ].iloc[0],
                key="prediction_farmer",
            )

            farmer_history = milk_data[
                milk_data["Farmer ID"] == selected_farmer
            ].copy()

            farmer_history["Date"] = pd.to_datetime(farmer_history["Date"], errors="coerce")
            farmer_history["Litres"] = pd.to_numeric(farmer_history["Litres"], errors="coerce")
            farmer_history = farmer_history.dropna(subset=["Date", "Litres"]).sort_values("Date")

            if len(farmer_history) >= 2:
                model = joblib.load("milk_model.pkl")

                previous = farmer_history["Litres"].astype(float).tolist()

                forecast = []

                for day in range(1, 8):
                    features = pd.DataFrame([{
                        "Previous_Day": previous[-1],
                        "Two_Days_Before": previous[-2],
                    }])

                    prediction = float(model.predict(features)[0])
                    prediction = max(0.0, prediction)

                    forecast.append({
                        "Day": day,
                        "Predicted Milk (Litres)": round(prediction, 2),
                    })

                    previous.append(prediction)

                forecast_df = pd.DataFrame(forecast)

                st.success("Milk production forecast generated successfully.")

                st.dataframe(forecast_df, use_container_width=True)

                fig = px.line(
                    forecast_df,
                    x="Day",
                    y="Predicted Milk (Litres)",
                    markers=True,
                    title="Next 7 Days Milk Production Forecast",
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning(
                    "This farmer needs at least two milk records "
                    "before prediction."
                )
        else:
            st.warning("Register a farmer and record milk first.")
    else:
        st.warning("Milk model not found. Run: python milk_model.py")

    st.divider()

    # MAIZE PREDICTION
    st.subheader("🌽 Maize Price Forecast")

    if os.path.exists("maize_models.pkl"):
        maize_data = load_csv_safe(MAIZE_FILE, ["Date", "Market", "Price"])
        maize_data["Date"] = pd.to_datetime(maize_data["Date"], errors="coerce")
        maize_data = maize_data.dropna(subset=["Date"])

        models = joblib.load("maize_models.pkl")

        predictions = []

        for market, details in models.items():
            model = details["model"]
            start_date = pd.to_datetime(details["start_date"])

            market_history = maize_data[
                maize_data["Market"] == market
            ].copy()

            if market_history.empty:
                continue

            last_date = market_history["Date"].max()

            for day in range(1, 8):
                future_date = last_date + pd.Timedelta(days=day)
                day_number = (future_date - start_date).days

                predicted_price = float(
                    model.predict(
                        pd.DataFrame({"Day": [day_number]})
                    )[0]
                )

                predictions.append({
                    "Market": market,
                    "Date": future_date,
                    "Predicted Price (KSh)": round(
                        max(0.0, predicted_price), 2
                    ),
                })

        if predictions:
            prediction_df = pd.DataFrame(predictions)

            st.success("Maize price forecasts generated successfully.")

            st.dataframe(prediction_df, use_container_width=True)

            fig = px.line(
                prediction_df,
                x="Date",
                y="Predicted Price (KSh)",
                color="Market",
                markers=True,
                title="Next 7 Days Maize Price Forecast",
            )

            st.plotly_chart(fig, use_container_width=True)

            latest_forecasts = (
                prediction_df.sort_values("Date")
                .groupby("Market")
                .tail(1)
            )

            best = latest_forecasts.loc[
                latest_forecasts["Predicted Price (KSh)"].idxmax()
            ]

            st.info(
                f"Highest predicted selling price: "
                f"{best['Market']} – "
                f"KSh {best['Predicted Price (KSh)']:,.2f}"
            )
        else:
            st.warning("No maize prediction models available.")
    else:
        st.warning("Maize model not found. Run: python maize_model.py")