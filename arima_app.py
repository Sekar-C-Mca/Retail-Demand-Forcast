import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from pandas.tseries.offsets import DateOffset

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
        color: white;
        border-radius: 5px;
        font-size: 18px;
        padding: 10px;
        margin-top: 20px;
    }

    .stNumberInput {
        border: 1px solid #007acc;
        border-radius: 5px;
        padding: 5px;
    }

    /* File uploader customization */
    .css-13sdm1d {
        border: 1px solid #007acc;
        border-radius: 10px;
        padding: 10px;
        background-color: #e6f7ff;
    }

    /* Footer credits */
    footer {
        visibility: hidden;
    }

    .footer::before {
        visibility: visible;
        content: 'ARIMA Forecasting Web App | Designed by [Your Name]';
        display: block;
        position: relative;
        color: gray;
        font-size: 12px;
        text-align: center;
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# App title
st.title("ARIMA and Seasonal ARIMA Forecasting")

# File upload section
uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
if uploaded_file is not None:
    # Read and process the file based on its type
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.xlsx'):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload a CSV or XLSX file.")
            st.stop()
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        st.stop()
    st.write("Data Preview:")
    st.dataframe(df.head())
    
    # Show column information
    st.write(f"**File has {len(df.columns)} columns:**")
    for i, col in enumerate(df.columns):
        st.write(f"{i+1}. {col}")
    
    # Let user select date and value columns
    st.write("**Please select your columns:**")
    date_col = st.selectbox("Select Date/Time Column:", df.columns.tolist())
    value_col = st.selectbox("Select Value Column:", df.columns.tolist())
    
    if date_col == value_col:
        st.error("Date and Value columns must be different!")
        st.stop()
    
    # Process the selected columns
    try:
        df_processed = df[[date_col, value_col]].copy()
        df_processed.columns = ["Month", "Sales"]
        df_processed['Month'] = pd.to_datetime(df_processed['Month'], errors='coerce')
        df_processed.dropna(subset=['Month'], inplace=True)
        
        # Sort by date to ensure monotonic index
        df_processed = df_processed.sort_values('Month')
        df_processed.set_index('Month', inplace=True)
        
        # Remove duplicate dates if any
        df_processed = df_processed[~df_processed.index.duplicated(keep='first')]
        
        # Don't force frequency - let ARIMA handle it naturally
        # This makes it work with any time series data (daily, weekly, monthly, etc.)
        
        # Use the processed dataframe
        df = df_processed
        
        # Show data info
        st.write(f"✅ **Data processed successfully!**")
        st.write(f"📊 **Data points:** {len(df)}")
        st.write(f"📅 **Date range:** {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
        st.write(f"📈 **Value range:** {df['Sales'].min():.2f} to {df['Sales'].max():.2f}")
        
    except Exception as e:
        st.error(f"Error processing selected columns: {str(e)}")
        st.write("**Troubleshooting tips:**")
        st.write("- Make sure your date column contains valid dates")
        st.write("- Check that your value column contains numeric data")
        st.write("- Ensure there are no completely empty rows")
        st.stop()

    st.write("Time Series Data:")
    st.line_chart(df['Sales'])

    # ARIMA parameters input
    p = st.number_input("AR(p) Order", min_value=0, max_value=5, value=1)
    d = st.number_input("Differencing (d)", min_value=0, max_value=2, value=1)
    q = st.number_input("MA(q) Order", min_value=0, max_value=5, value=1)
    seasonal_order = (
        st.number_input("Seasonal AR Order", min_value=0, max_value=5, value=1),
        st.number_input("Seasonal Differencing", min_value=0, max_value=2, value=1),
        st.number_input("Seasonal MA Order", min_value=0, max_value=5, value=1),
        12  # Seasonal period
    )

    # Model training and forecasting
    if st.button("Train Model"):
        try:
            with st.spinner('Training ARIMA model...'):
                # Ensure the data is properly formatted
                st.write(f"Training with {len(df)} data points")
                st.write(f"Date range: {df.index.min()} to {df.index.max()}")
                
                # Create and fit the model
                model = sm.tsa.statespace.SARIMAX(df['Sales'], 
                                                  order=(p, d, q), 
                                                  seasonal_order=seasonal_order)
                results = model.fit()
                
                st.success("Model trained successfully!")
                
                # Display model summary
                st.write("**Model Summary:**")
                st.write(results.summary())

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

                    # Generate forecasts
                    forecast = results.predict(start=len(df), end=len(df) + forecast_periods - 1, dynamic=True)
                    df['forecast'] = results.predict(start=0, end=len(df) - 1, dynamic=True)
                    future_df['forecast'] = forecast

                    combined_df = pd.concat([df[['Sales', 'forecast']], future_df[['forecast']]])

                    st.write("**Forecasted Data:**")
                    st.line_chart(combined_df)
                    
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
