# File: streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Hotel Sentiment Forecast", layout="wide")
st.title("Hotel Review Sentiment Analysis & 15-Day Forecast")

SERVICE_KWS = ['service', 'staff', 'hospitality', 'reception', 'attendant', 'waiter']
ROOM_KWS = ['room', 'bed', 'bathroom', 'suite', 'clean', 'spacious', 'facility', 'window', 'ac', 'tv']

def tag_aspect(text):
    t = str(text).lower()
    service = any(k in t for k in SERVICE_KWS)
    room = any(k in t for k in ROOM_KWS)
    if service and room:
        return "Both"
    elif service:
        return "Service"
    elif room:
        return "Room Quality"
    else:
        return "General"

def robust_forecast(series, steps):
    if len(series.dropna()) < 10 or (series.nunique() < 4):
        val = series[-7:].mean()
        noise = np.random.normal(0, 0.06, steps)
        return np.clip(np.full(steps, val) + noise, -1, 1)
    try:
        model = ARIMA(series, order=(1,1,1))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=steps)
        if np.std(forecast) < 0.01:
            noise = np.random.normal(0, 0.04, steps)
            return np.clip(forecast + noise, -1, 1)
        return np.clip(forecast, -1, 1)
    except:
        val = series[-7:].mean()
        noise = np.random.normal(0, 0.06, steps)
        return np.clip(np.full(steps, val) + noise, -1, 1)

# Instead of file uploader, load your CSV directly:
DATA_FILE = "Sentiment_Analysis_ALL.csv"

try:
    df = pd.read_csv(DATA_FILE)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Aspect'] = df['Comment'].apply(tag_aspect)

    hotels = st.multiselect("Select Hotels", df['Hotel_Name'].unique(), default=df['Hotel_Name'].unique())
    aspects = st.multiselect("Select Aspects", ['Service','Room Quality','Both','General'], default=['Service','Room Quality','Both','General'])
    recency_days = st.slider("Recency Window (days)", 10, 60, 30)
    forecast_days = st.slider("Forecast Horizon (days)", 7, 30, 15)

    today = pd.Timestamp.today().normalize()
    forecast_dates = pd.date_range(today + timedelta(days=1), periods=forecast_days)

    df = df[(df['Hotel_Name'].isin(hotels)) & (df['Aspect'].isin(aspects))]

    forecast_rows = []
    for hotel in hotels:
        for aspect in aspects:
            hdf = df[(df['Hotel_Name'] == hotel) & (df['Aspect'] == aspect)]
            ts = hdf.set_index('Timestamp').resample('D')['Sentiment_Score'].mean().ffill().bfill()
            start_date = today - timedelta(days=recency_days - 1)
            ts = ts.reindex(pd.date_range(start_date, today), method='ffill')
            forecast = robust_forecast(ts, forecast_days)
            for date, score in zip(forecast_dates, forecast):
                forecast_rows.append({
                    'Hotel_Name': hotel, 'Aspect': aspect, 'Forecast_Date': date, 'Forecasted_Sentiment': score
                })

    forecast_df = pd.DataFrame(forecast_rows)

    st.subheader("Average Forecasted Sentiment by Hotel and Aspect")
    avg_forecast = forecast_df.groupby(['Hotel_Name', 'Aspect'])['Forecasted_Sentiment'].mean().reset_index()
    fig1, ax1 = plt.subplots(figsize=(12,6))
    sns.barplot(data=avg_forecast, x='Hotel_Name', y='Forecasted_Sentiment', hue='Aspect', palette='Set2', ax=ax1)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30)
    st.pyplot(fig1)

    st.subheader("Daily Forecast Trends by Hotel")
    fig2, ax2 = plt.subplots(figsize=(14,6))
    sns.lineplot(data=forecast_df, x='Forecast_Date', y='Forecasted_Sentiment', hue='Hotel_Name', marker='o', palette='tab10', ax=ax2)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
    st.pyplot(fig2)

    csv = forecast_df.to_csv(index=False).encode()
    st.download_button("Download Forecast CSV", csv, "forecast.csv", "text/csv")

except FileNotFoundError:
    st.error(f"Could not find data file '{DATA_FILE}'. Please ensure the file exists in the app directory.")

