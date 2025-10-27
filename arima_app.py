import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from pandas.tseries.offsets import DateOffset
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path
import os
from dotenv import load_dotenv
import warnings
import io
import json

# Custom CSS for a professional look
st.markdown("""
    <style>
    /* Overall layout adjustments */
    .main {
        background-color: #f5f5f5;
        padding: 20px;
        border-radius: 8px;
    }
    
    /* Title styling */
    h1 {
        color: #004d99;
        text-align: center;
        font-family: 'Arial', sans-serif;
    }

    /* Dataframe and Chart styling */
    .css-1aumxhk {
        background-color: white;
        border-radius: 10px;
        padding: 10px;
        margin-top: 20px;
    }
    
    /* Button and number input styling */
    button {
        background-color: #007acc;
    }

        # Use India_Index.csv as the default data source; override with uploaded if given
        df = None
        source_label = "Default: India_Index.csv (local)"
        if uploaded is not None:
            try:
                if uploaded.name.lower().endswith('.csv'):
                    df = pd.read_csv(uploaded)
                else:
                    df = pd.read_excel(uploaded)
                source_label = f"Uploaded: {uploaded.name}"
            except Exception as e:
                st.sidebar.error(f"Failed to read uploaded file: {e}")

        if df is None:
            try:
                df = pd.read_csv("India_Index.csv")
                source_label = "India_Index.csv (local)"
            except Exception as e:
                st.error(f"Error loading India_Index.csv: {str(e)}")
                st.stop()

    </style>
""", unsafe_allow_html=True)

# App title
st.title("Demand Forecasting - Multiple Models")

# Small top-left uploader (sidebar) to optionally override default data
load_dotenv()
# Reduce noisy gRPC/absl logs from Google client
os.environ.setdefault('GRPC_VERBOSITY', 'ERROR')
os.environ.setdefault('GRPC_TRACE', '')
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass
st.sidebar.subheader("Data")
uploaded = st.sidebar.file_uploader("Upload CSV/XLSX (optional)", type=["csv", "xlsx"], help="Overrides the default Zepto file for this session")

# Use India_Index.csv as the default data source; override with uploaded if given
df = None
source_label = "Default: India_Index.csv (local)"
if uploaded is not None:
    try:
        if uploaded.name.lower().endswith('.csv'):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
        source_label = f"Uploaded: {uploaded.name}"
    except Exception as e:
        st.sidebar.error(f"Failed to read uploaded file: {e}")

if df is None:
    try:
        df = pd.read_csv("India_Index.csv")
        source_label = "India_Index.csv (local)"
    except Exception as e:
        st.error(f"Error loading India_Index.csv: {str(e)}")
        st.stop()

st.caption(f"Data source: {source_label}")

# No revenue enrichment for India_Index.csv; suggest columns for CPI/Index analysis
############################
# 1) Choose model FIRST
############################
st.subheader("Model Selection")
model_names = {
    "ARIMA": "Standard ARIMA model for non-seasonal time series with trends.",
    "SARIMA": "Seasonal ARIMA handles trend and seasonality well with interpretable parameters.",
    "Exponential Smoothing (Holt-Winters)": "Great baseline for seasonal retail data; fast and robust.",
    "Holt Linear Trend": "Good when there's a trend but weak or no seasonality.",
    "Theta": "Simple, strong performer on many series (M3 winner)."
}
model_choice = st.selectbox("Choose a model", list(model_names.keys()), key="model_select_main")
st.info(model_names[model_choice])

# Show preview only after model selected
st.write("Data Preview:")
st.dataframe(df.head())

st.write(f"**File has {len(df.columns)} columns:**")
for i, col in enumerate(df.columns):
    st.write(f"{i+1}. {col}")

# Try to auto-detect sensible defaults
col_names = df.columns.tolist()
date_like_candidates = []
for c in col_names:
    try:
        s = df[c]
        if getattr(s, 'isna', lambda: False)().all():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            parsed = pd.to_datetime(s, errors='coerce')
        if parsed.notna().mean() > 0.6:
            date_like_candidates.append(c)
    except Exception:
        continue

numeric_candidates = [c for c in col_names if pd.api.types.is_numeric_dtype(df[c])]

default_date_idx = col_names.index(date_like_candidates[0]) if date_like_candidates else 0
default_value_idx = None
for c in col_names:
    if c in numeric_candidates and c != col_names[default_date_idx]:
        default_value_idx = col_names.index(c)
        break
if default_value_idx is None:
    # fallback: first column different from date
    default_value_idx = 1 if default_date_idx == 0 and len(col_names) > 1 else 0
    if default_value_idx == default_date_idx and len(col_names) > 1:
        default_value_idx = (default_date_idx + 1) % len(col_names)

# Let user select date and value columns
st.write("**Please select your columns:**")
date_col = st.selectbox("Select Date/Time Column:", col_names, index=default_date_idx, key="date_col_select")
value_col = st.selectbox("Select Value Column:", col_names, index=default_value_idx, key="value_col_select")

if date_col == value_col:
    st.warning("Date and Value columns were identical; please select different columns.")
    st.stop()

with st.expander("Recommended configurations for India Index dataset"):
    # Build enhanced guidance based on columns found and model strengths
    has_year_month = 'Year' in col_names and 'Month' in col_names
    has_sector = 'Sector' in col_names
    has_general_index = 'General index' in col_names
    date_suggestion = date_like_candidates[0] if date_like_candidates else None

    st.write("### Date Configuration")
    if has_year_month:
        st.markdown("- Use `Year` and `Month` columns to create a monthly datetime index. The application will automatically combine these into proper time series data.")
    elif date_suggestion:
        st.markdown(f"- Use `{date_suggestion}` as your date column (system detected it as a parseable date format)")
    else:
        st.markdown("- You'll need to combine Year and Month columns to create a proper time series index.")
    
    st.write("### Sector Selection")
    if has_sector:
        st.markdown("- Consider filtering by `Sector` before analysis:")
        st.markdown("  - `Rural+Urban`: Best for general nationwide forecasting")
        st.markdown("  - `Rural`: Use when focusing on rural economic patterns")
        st.markdown("  - `Urban`: Use when focusing on urban inflation trends")
        st.markdown("- Filter by sector first before selecting your index columns.")
        
    st.write("### Optimal Model & Index Combinations")
    st.markdown("#### ARIMA")
    st.markdown("- Best for indices with minimal seasonality but clear trends:")
    st.markdown("  - `Education`: Shows steady growth without strong seasonal patterns")
    st.markdown("  - `Personal care and effects`: Often has trend without seasonality")
    st.markdown("  - `Miscellaneous`: General indices with reduced seasonal effects")
    st.markdown("- Recommended parameters: p=1, d=1, q=1 (start with these and tune)")
    
    st.markdown("#### SARIMA")
    st.markdown("- Best for indices with strong seasonal patterns:")
    st.markdown("  - `Vegetables`: Shows strong seasonal price fluctuations")
    st.markdown("  - `Fruits`: Has seasonal production and price patterns") 
    st.markdown("  - `Fuel and light`: Shows seasonal demand patterns")
    st.markdown("- Recommended parameters: p=1, d=1, q=1, P=1, D=1, Q=1, m=12 (yearly seasonality)")
    
    st.markdown("#### Exponential Smoothing (Holt-Winters)")
    st.markdown("- Great for indices with clearer trends and seasonal effects:")
    st.markdown("  - `General index`: Captures overall inflation trends with seasonality")
    st.markdown("  - `Food and beverages`: Shows both trend and seasonal patterns")
    st.markdown("  - `Housing`: Good for long-term trend analysis")
    st.markdown("- Set seasonal_periods=12 for monthly data")
    
    st.markdown("#### Holt Linear Trend")
    st.markdown("- Best for indices with strong trends but minimal seasonality:")
    st.markdown("  - `Education`: Typically shows steady upward trend")
    st.markdown("  - `Health`: Often displays consistent price increases")
    st.markdown("  - `Transport and communication`: Generally follows technological and infrastructure trends")
    
    st.markdown("#### Theta")
    st.markdown("- Excellent general-purpose forecaster for most indices:")
    st.markdown("  - `General index`: Good baseline forecasts")
    st.markdown("  - Any category when unsure about patterns")
    st.markdown("  - Great for comparing against more complex models")
    
    st.write("### Data Frequency and Forecast Horizon")
    st.markdown("- This dataset contains monthly data (2013-2020)")
    st.markdown("- Recommended forecast horizon: 3-12 months")
    st.markdown("- For seasonal models, use multiples of 12 for seasonal_periods")


# Helper: build time series consistently
def build_time_series(df_raw: pd.DataFrame, date_name: str, value_name: str) -> pd.DataFrame:
    tmp = df_raw[[date_name, value_name]].copy()
    tmp.columns = ["Month", "Sales"]
    parsed = pd.to_datetime(tmp['Month'], errors='coerce')
    valid_ratio = parsed.notna().mean()
    if valid_ratio < 0.6:
        # synthesize daily index
        tmp = tmp.drop(columns=['Month'])
        idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(tmp), freq='D')
        tmp.insert(0, 'Month', idx)
    else:
        tmp['Month'] = parsed
    tmp['Sales'] = pd.to_numeric(tmp['Sales'], errors='coerce')
    tmp = tmp.dropna(subset=['Month', 'Sales'])
    tmp = tmp.sort_values('Month')
    tmp = tmp[~tmp['Month'].duplicated(keep='first')]
    tmp = tmp.set_index('Month')
    # ensure a regular frequency for forecasting
    freq = pd.infer_freq(tmp.index)
    if not freq:
        freq = 'D'
    # aggregate to the chosen frequency (sum for demand)
    tmp = tmp.resample(freq).sum()
    # fill missing values by time interpolation
    tmp['Sales'] = tmp['Sales'].interpolate(method='time')
    return tmp

# Prepare processed df once for downstream steps
try:
    df = build_time_series(df, date_col, value_col)
    st.write(f"**Data processed successfully!**")
    st.write(f"**Data points:** {len(df)}")
    st.write(f"**Date range:** {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    st.write(f"**Value range:** {df['Sales'].min():.2f} to {df['Sales'].max():.2f}")
except Exception as e:
    st.error(f"Error processing selected columns: {str(e)}")
    st.stop()

# Helper: infer seasonal period s
def infer_seasonal_period(index: pd.DatetimeIndex) -> int:
    if len(index) < 3:
        return 12
    diffs = (index[1:] - index[:-1]).days
    median_days = int(pd.Series(diffs).median()) if len(diffs) else 30
    if median_days <= 2:
        return 7  # daily data -> weekly seasonality
    if 25 <= median_days <= 35:
        return 12  # monthly -> yearly seasonality
    if 6 <= median_days <= 9:
        return 4   # weekly -> monthly-like quarter
    return 12

# Auto evaluation across models
st.subheader("Auto Select Best Model")
if st.button("Evaluate All Models"):
    with st.spinner('Evaluating models...'):
        # Use already processed series
        series = df['Sales']

        if len(series) < 10:
            st.warning('Not enough data points to evaluate models (need at least 10).')
        else:
            s = infer_seasonal_period(series.index)
            split_idx = int(len(series) * 0.8)
            train, test = series.iloc[:split_idx], series.iloc[split_idx:]

            results_rows = []

            # 1) SARIMA simple grid
            try:
                sarima_model = sm.tsa.statespace.SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,s))
                sarima_res = sarima_model.fit(disp=False)
                sarima_val = sarima_res.predict(start=len(train), end=len(train)+len(test)-1, dynamic=True)
                mae = mean_absolute_error(test, sarima_val)
                rmse = mean_squared_error(test, sarima_val, squared=False)
                mape = (abs((test - sarima_val) / test).replace([np.inf, -np.inf], pd.NA).dropna()).mean() * 100 if (test != 0).any() else pd.NA
                results_rows.append({"Model": "SARIMA(1,1,1)(1,1,1,s)", "MAE": mae, "RMSE": rmse, "MAPE%": float(mape) if mape==mape else None})
            except Exception:
                results_rows.append({"Model": "SARIMA(1,1,1)(1,1,1,s)", "MAE": None, "RMSE": None, "MAPE%": None})

            # 2) Holt-Winters
            try:
                hw_model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=s, damped_trend=True)
                hw_res = hw_model.fit(optimized=True)
                hw_val = hw_res.forecast(steps=len(test))
                mae = mean_absolute_error(test, hw_val)
                rmse = mean_squared_error(test, hw_val, squared=False)
                mape = (abs((test - hw_val) / test).replace([np.inf, -np.inf], pd.NA).dropna()).mean() * 100 if (test != 0).any() else pd.NA
                results_rows.append({"Model": "Holt-Winters add/add", "MAE": mae, "RMSE": rmse, "MAPE%": float(mape) if mape==mape else None})
            except Exception:
                results_rows.append({"Model": "Holt-Winters add/add", "MAE": None, "RMSE": None, "MAPE%": None})

            # 3) Holt Linear Trend
            try:
                holt_model = sm.tsa.Holt(train, damped_trend=True)
                holt_res = holt_model.fit(optimized=True)
                holt_val = holt_res.forecast(steps=len(test))
                mae = mean_absolute_error(test, holt_val)
                rmse = mean_squared_error(test, holt_val, squared=False)
                mape = (abs((test - holt_val) / test).replace([np.inf, -np.inf], pd.NA).dropna()).mean() * 100 if (test != 0).any() else pd.NA
                results_rows.append({"Model": "Holt Linear (damped)", "MAE": mae, "RMSE": rmse, "MAPE%": float(mape) if mape==mape else None})
            except Exception:
                results_rows.append({"Model": "Holt Linear (damped)", "MAE": None, "RMSE": None, "MAPE%": None})

            # 4) Theta
            try:
                # Theta requires frequency-aware index; ensure RangeIndex fallback
                train_theta = train.copy()
                train_theta.index = pd.RangeIndex(start=0, stop=len(train_theta))
                theta_model = ThetaModel(train_theta, period=s)
                theta_res = theta_model.fit()
                theta_val = theta_res.forecast(steps=len(test))
                mae = mean_absolute_error(test, theta_val)
                rmse = mean_squared_error(test, theta_val, squared=False)
                mape = (abs((test - theta_val) / test).replace([np.inf, -np.inf], pd.NA).dropna()).mean() * 100 if (test != 0).any() else pd.NA
                results_rows.append({"Model": "Theta", "MAE": mae, "RMSE": rmse, "MAPE%": float(mape) if mape==mape else None})
            except Exception:
                results_rows.append({"Model": "Theta", "MAE": None, "RMSE": None, "MAPE%": None})

            results_df = pd.DataFrame(results_rows)
            st.write("Model comparison (lower is better):")
            st.dataframe(results_df)

            # Pick winner by MAPE then RMSE then MAE
            numeric_df = results_df.dropna(subset=['MAPE%'], how='all')
            if not numeric_df.empty:
                winner = numeric_df.sort_values(by=['MAPE%', 'RMSE', 'MAE'], na_position='last').iloc[0]
                st.success(f"Recommended model: {winner['Model']} (MAPE: {winner['MAPE%']:.2f}% | RMSE: {winner['RMSE']:.3f} | MAE: {winner['MAE']:.3f})")
            else:
                st.warning('Could not compute metrics for the given columns; please verify date/value selections.')

# Quick preview of processed series
st.write("Time Series Data:")
st.line_chart(df['Sales'])

 # Model selection and parameters
st.subheader("Model Selection")
model_names = {
    "ARIMA": "Standard ARIMA model for non-seasonal time series with trends.",
    "SARIMA": "Seasonal ARIMA handles trend and seasonality well with interpretable parameters.",
    "Exponential Smoothing (Holt-Winters)": "Great baseline for seasonal retail data; fast and robust.",
    "Holt Linear Trend": "Good when there's a trend but weak or no seasonality.",
    "Theta": "Simple, strong performer on many series (M3 winner)."
}
model_choice = st.selectbox("Choose a model", list(model_names.keys()))
st.info(model_names[model_choice])

detected_period = 12
st.caption("Tip: Set seasonal period to 7 for daily weekly seasonality, 12 for monthly, 4 for quarterly, etc.")

if model_choice == "ARIMA":
    p = st.number_input("AR(p) Order", min_value=0, max_value=5, value=1)
    d = st.number_input("Differencing (d)", min_value=0, max_value=2, value=1)
    q = st.number_input("MA(q) Order", min_value=0, max_value=5, value=1)
elif model_choice == "SARIMA":
    p = st.number_input("AR(p) Order", min_value=0, max_value=5, value=1)
    d = st.number_input("Differencing (d)", min_value=0, max_value=2, value=1)
    q = st.number_input("MA(q) Order", min_value=0, max_value=5, value=1)
    P = st.number_input("Seasonal AR (P)", min_value=0, max_value=5, value=1)
    D = st.number_input("Seasonal Diff (D)", min_value=0, max_value=2, value=1)
    Q = st.number_input("Seasonal MA (Q)", min_value=0, max_value=5, value=1)
    s = st.number_input("Seasonal Period (s)", min_value=0, max_value=365, value=detected_period)
    seasonal_order = (P, D, Q, s)
elif model_choice == "Exponential Smoothing (Holt-Winters)":
    s = st.number_input("Seasonal Period (s)", min_value=0, max_value=365, value=detected_period)
    trend = st.selectbox("Trend", [None, "add", "mul"], index=1, key="trend_select")
    seasonal = st.selectbox("Seasonal", [None, "add", "mul"], index=1, key="seasonal_select")
    damped = st.checkbox("Damped trend", value=True)
elif model_choice == "Holt Linear Trend":
    damped = st.checkbox("Damped trend", value=True)
elif model_choice == "Theta":
    s = st.number_input("Seasonal Period (s)", min_value=0, max_value=365, value=detected_period)

    # Model training and forecasting
    if st.button("Train Model"):
        try:
            with st.spinner('Training model...'):
                # Ensure the data is properly formatted
                st.write(f"Training with {len(df)} data points")
                st.write(f"Date range: {df.index.min()} to {df.index.max()}")
                
                # Simple train/validation split for metrics
                split_idx = int(len(df) * 0.8) if len(df) > 10 else len(df) - 2
                train, test = df.iloc[:split_idx], df.iloc[split_idx:]

                if model_choice == "ARIMA":
                    model = sm.tsa.statespace.SARIMAX(train['Sales'], order=(p, d, q))
                elif model_choice == "SARIMA":
                    model = sm.tsa.statespace.SARIMAX(train['Sales'], order=(p, d, q), seasonal_order=seasonal_order)
                    results = model.fit()
                    val_forecast = results.predict(start=len(train), end=len(train)+len(test)-1, dynamic=True)
                elif model_choice == "Exponential Smoothing (Holt-Winters)":
                    model = ExponentialSmoothing(train['Sales'], trend=trend, damped_trend=damped, seasonal=seasonal, seasonal_periods=s if s > 0 else None)
                    results = model.fit(optimized=True)
                    val_forecast = results.forecast(steps=len(test))
                elif model_choice == "Holt Linear Trend":
                    model = sm.tsa.Holt(train['Sales'], damped_trend=damped)
                    results = model.fit(optimized=True)
                    val_forecast = results.forecast(steps=len(test))
                elif model_choice == "Theta":
                    model = ThetaModel(train['Sales'], period=s if s > 0 else None)
                    results = model.fit()
                    val_forecast = results.forecast(steps=len(test))
                else:
                    st.error("Unknown model selection")
                    st.stop()
                
                st.success("Model trained successfully!")
                
                # Display model summary
                st.write("**Model Summary:**")
                try:
                    st.write(results.summary())
                except Exception:
                    st.write(str(results.params) if hasattr(results, 'params') else "(summary not available)")

                # Generate forecasts
                with st.spinner('Generating forecasts...'):
                    # Calculate forecast period based on data frequency
                    forecast_periods = min(24, len(df) // 2)  # Forecast up to 24 periods or half the data length
                    
                    # Generate future dates based on the data's natural frequency
                    if len(df) > 1:
                        # Calculate average time difference between consecutive dates
                        time_diffs = df.index[1:] - df.index[:-1]
                        avg_diff = time_diffs.mean()
                        
                        # Generate future dates
                        future_dates = [df.index[-1] + avg_diff * (x + 1) for x in range(forecast_periods)]
                    else:
                        # Fallback to monthly if we can't determine frequency
                        future_dates = [df.index[-1] + DateOffset(months=x+1) for x in range(forecast_periods)]
                    
                    future_df = pd.DataFrame(index=future_dates, columns=df.columns)

                    # Fit on full data for final forecast
                    if model_choice == "ARIMA":
                        full_model = sm.tsa.statespace.SARIMAX(df['Sales'], order=(p, d, q))
                        full_results = full_model.fit()
                        forecast = full_results.predict(start=len(df), end=len(df) + forecast_periods - 1, dynamic=True)
                        df['forecast'] = full_results.predict(start=0, end=len(df) - 1, dynamic=True)
                    elif model_choice == "SARIMA":
                        full_model = sm.tsa.statespace.SARIMAX(df['Sales'], order=(p, d, q), seasonal_order=seasonal_order)
                        full_results = full_model.fit()
                        forecast = full_results.predict(start=len(df), end=len(df) + forecast_periods - 1, dynamic=True)
                        df['forecast'] = full_results.predict(start=0, end=len(df) - 1, dynamic=True)
                    elif model_choice == "Exponential Smoothing (Holt-Winters)":
                        full_model = ExponentialSmoothing(df['Sales'], trend=trend, damped_trend=damped, seasonal=seasonal, seasonal_periods=s if s > 0 else None)
                        full_results = full_model.fit(optimized=True)
                        forecast = full_results.forecast(steps=forecast_periods)
                        df['forecast'] = full_results.fittedvalues
                    elif model_choice == "Holt Linear Trend":
                        full_model = sm.tsa.Holt(df['Sales'], damped_trend=damped)
                        full_results = full_model.fit(optimized=True)
                        forecast = full_results.forecast(steps=forecast_periods)
                        df['forecast'] = full_results.fittedvalues
                    elif model_choice == "Theta":
                        full_model = ThetaModel(df['Sales'], period=s if s > 0 else None)
                        full_results = full_model.fit()
                        forecast = full_results.forecast(steps=forecast_periods)
                        df['forecast'] = full_results.fittedvalues
                    future_df['forecast'] = forecast

                    combined_df = pd.concat([df[['Sales', 'forecast']], future_df[['forecast']]])

                    st.write("**Forecasted Data:**")
                    st.line_chart(combined_df)
                    
                    # Validation metrics
                    if len(test) > 0:
                        try:
                            val_forecast = val_forecast.set_axis(test.index)
                        except Exception:
                            pass
                        try:
                            mae = mean_absolute_error(test['Sales'], val_forecast)
                            rmse = mean_squared_error(test['Sales'], val_forecast, squared=False)
                            mape = (abs((test['Sales'] - val_forecast) / test['Sales']).replace([np.inf, -np.inf], np.nan).dropna()).mean() * 100 if (test['Sales'] != 0).any() else np.nan
                            st.write("**Validation Metrics (last 20%)**")
                            st.write(f"MAE: {mae:.3f}  |  RMSE: {rmse:.3f}  |  MAPE: {mape:.2f}%")
                        except Exception:
                            pass

                    # Show forecast statistics
                    st.write("**Forecast Statistics:**")
                    st.write(f"Forecast period: {forecast_periods} periods")
                    st.write(f"Forecast range: {forecast.min():.2f} to {forecast.max():.2f}")
                    st.write(f"Average forecast: {forecast.mean():.2f}")
                    
                    # Show first few forecast values
                    st.write("**First 10 Forecast Values:**")
                    forecast_series = pd.Series(forecast, index=future_dates)
                    st.dataframe(forecast_series.head(10))
                    
        except Exception as e:
            st.error(f"Error training model: {str(e)}")
            st.write("Please check your data and try again.")
