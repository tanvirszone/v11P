import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk

st.set_page_config(page_title="Brooklyn Crash Intelligence Dashboard", layout="wide")

st.title("🚗 🗽🏙️🍎🚕 Brooklyn Crash Injury Intelligence Dashboard")

# -------------------------------
# Load data
# -------------------------------

df = pd.read_csv("data/brooklyn_processed.csv")
df["CRASH DATE"] = pd.to_datetime(df["CRASH DATE"])

with open("models/trained_models.pkl","rb") as f:
    models = pickle.load(f)

knn = models["knn"]
svr = models["svr"]
dt = models["dt"]
stack = models["stack"]

# -------------------------------
# Sidebar filters
# -------------------------------

st.sidebar.header("Dashboard Controls")

start_date = st.sidebar.date_input(
    "Start Date",
    df["CRASH DATE"].min()
)

end_date = st.sidebar.date_input(
    "End Date",
    df["CRASH DATE"].max()
)

filtered = df[
    (df["CRASH DATE"] >= pd.to_datetime(start_date)) &
    (df["CRASH DATE"] <= pd.to_datetime(end_date))
]

# -------------------------------
# Summary metrics
# -------------------------------

st.subheader("📊 Key Statistics")

col1,col2,col3,col4 = st.columns(4)

col1.metric("Days Observed",len(filtered))
col2.metric("Total Injuries",int(filtered["DAILY_INJURIES"].sum()))
col3.metric("Average Injuries / Day",round(filtered["DAILY_INJURIES"].mean(),2))
col4.metric("Max Injuries in a Day",int(filtered["DAILY_INJURIES"].max()))

# -------------------------------
# Tabs
# -------------------------------

tab1,tab2,tab3,tab4,tab5 = st.tabs([
    "Time Trends",
    "Geographic View",
    "Weather & Seasonality",
    "Model Predictions",
    "Future Prediction"
])

# =====================================================
# TAB 1 — TIME SERIES INSIGHTS
# =====================================================

with tab1:

    st.header("Daily Injury Trend")

    fig = px.line(
        filtered,
        x="CRASH DATE",
        y="DAILY_INJURIES"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("7 Day Moving Average")

    filtered["rolling7"] = filtered["DAILY_INJURIES"].rolling(7).mean()

    fig2 = px.line(
        filtered,
        x="CRASH DATE",
        y=["DAILY_INJURIES","rolling7"]
    )

    st.plotly_chart(fig2,use_container_width=True)

    st.subheader("Injury Distribution")

    fig3 = px.histogram(
        filtered,
        x="DAILY_INJURIES",
        nbins=40
    )

    st.plotly_chart(fig3,use_container_width=True)

# =====================================================
# TAB 2 — MAP + HOSPITALS
# =====================================================

with tab2:

    st.header("Brooklyn Emergency Infrastructure Map")

    hospitals = pd.DataFrame({

        "name":[
            "NYU Langone Hospital Brooklyn",
            "Maimonides Medical Center",
            "NY Presbyterian Brooklyn Methodist"
        ],

        "lat":[
            40.6457,
            40.6397,
            40.6683
        ],

        "lon":[
            -74.0203,
            -73.9989,
            -73.9797
        ]
    })

    layer = pdk.Layer(
        "ScatterplotLayer",
        hospitals,
        get_position='[lon, lat]',
        get_color='[200,30,0,160]',
        get_radius=800,
    )

    view_state = pdk.ViewState(
        latitude=40.65,
        longitude=-73.95,
        zoom=10,
        pitch=0
    )

    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style="mapbox://styles/mapbox/light-v9"
    ))

    st.write("Hospitals pinned represent major trauma-care access points for Brooklyn.")

# =====================================================
# TAB 3 — WEATHER & SEASONALITY
# =====================================================

with tab3:

    st.header("Temperature vs Injuries")

    fig = px.scatter(
        filtered,
        x="DAILY_TEMP",
        y="DAILY_INJURIES",
        trendline="ols"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Weekday vs Weekend")

    fig2 = px.box(
        filtered,
        x="is_weekend",
        y="DAILY_INJURIES"
    )

    st.plotly_chart(fig2,use_container_width=True)

    st.subheader("Correlation Heatmap")

    corr = filtered.corr(numeric_only=True)

    fig3 = px.imshow(
        corr,
        color_continuous_scale="RdBu",
        aspect="auto"
    )

    st.plotly_chart(fig3,use_container_width=True)

# =====================================================
# TAB 4 — MODEL PERFORMANCE
# =====================================================

with tab4:

    st.header("Model Prediction Comparison")

    y = df["DAILY_INJURIES"]
    X = df.drop(columns=["CRASH DATE","DAILY_INJURIES"])

    split = int(len(df)*0.8)

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    knn_pred = knn.predict(X_test)
    svr_pred = svr.predict(X_test)
    dt_pred = dt.predict(X_test)
    stack_pred = stack.predict(X_test)

    pred_df = pd.DataFrame({

        "Actual":y_test.values,
        "KNN":knn_pred,
        "SVR":svr_pred,
        "DecisionTree":dt_pred,
        "Stacked":stack_pred

    })

    fig = px.line(pred_df.head(200))

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Prediction Error Distribution")

    error = pred_df["Actual"] - pred_df["Stacked"]

    fig2 = px.histogram(error,nbins=50)

    st.plotly_chart(fig2,use_container_width=True)

# =====================================================
# TAB 5 — FUTURE PREDICTION TOOL
# =====================================================

with tab5:

    st.header("Predict Future Crash Injuries")

    future_date = st.date_input(
        "Select Future Date"
    )

    last_row = df.iloc[-1:].copy()

    new_row = last_row.copy()

    new_row["day_of_week"] = pd.to_datetime(future_date).dayofweek
    new_row["month"] = pd.to_datetime(future_date).month
    new_row["is_weekend"] = int(new_row["day_of_week"].values[0] in [5,6])

    new_row["dow_sin"] = np.sin(2*np.pi*new_row["day_of_week"]/7)
    new_row["dow_cos"] = np.cos(2*np.pi*new_row["day_of_week"]/7)

    new_row["month_sin"] = np.sin(2*np.pi*new_row["month"]/12)
    new_row["month_cos"] = np.cos(2*np.pi*new_row["month"]/12)

    X_future = new_row.drop(columns=["CRASH DATE","DAILY_INJURIES"])

    prediction = stack.predict(X_future)[0]

    st.metric(
        "Predicted Injuries",
        round(prediction)
    )

    st.write("Prediction based on trained stacking model.")
