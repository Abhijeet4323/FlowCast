
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import datetime
import subprocess
import sys


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FlowCast",
    page_icon="🚦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]


# ==========================================
# 2. MODEL INPUT FEATURES
# ==========================================

FEATURE_COLUMNS = [
    "latitude", "longitude", "road_capacity",
    "temperature", "rainfall", "visibility",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "month_sin", "month_cos", "is_weekend",
    "public_holiday", "event_flag", "roadwork_flag",
    "weather_is_rain", "weather_is_clear",
    "weather_is_cloudy", "weather_is_fog",
    "holiday_weekend_interaction",
    "event_weekend_interaction",
    "roadwork_rain_interaction",
    "holiday_event_interaction",
    "traffic_volume_lag_1",
    "traffic_volume_lag_2",
    "traffic_volume_lag_48",
    "traffic_roll_mean_4",
    "traffic_roll_std_4",
    "traffic_roll_mean_8",
    "traffic_roll_std_8",
    "road_id",
    "weather_condition"
]


# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_prediction_assets():

    model = joblib.load(
        BASE_DIR / "models" / "xgboost_model.joblib"
    )

    preprocessor = joblib.load(
        BASE_DIR / "models" / "preprocessor.joblib"
    )

    df = pd.read_csv(
        BASE_DIR / "data" / "processed" / "traffic_features.csv"
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["timestamp", "road_id"]
    ).copy()

    return model, preprocessor, df


# ==========================================
# 4. NAVIGATION
# ==========================================

st.sidebar.title("🚦 FlowCast Navigation")

views = [
    "Live Prediction",
    "Historical Trends",
    "Congestion Heatmap",
    "Road Comparison",
    "Model Performance",
    "Feature Importance",
    "Forecast Visualization",
    "Prediction Confidence",
    "Weather vs Traffic",
    "Data Upload",
    "Model Training",
    "Reports & Insights"
]

selected_view = st.sidebar.selectbox(
    "Select Dashboard View",
    views
)

st.title("🚦 FlowCast")
st.subheader("Smart Traffic Flow Prediction System")

st.caption(
    "Smart Traffic Flow Prediction using Machine Learning"
)


# ==========================================
# 5. LIVE PREDICTION
# ==========================================

if selected_view == "Live Prediction":

    st.header("Live Prediction")

    st.info(
        "This version uses the latest available historical "
        "traffic records. It is not a real-time traffic feed."
    )

    try:

        model, preprocessor, df = load_prediction_assets()

        latest_records = (
            df.sort_values("timestamp")
            .groupby("road_id")
            .tail(1)
            .sort_values("road_id")
        )

        road_list = latest_records["road_id"].tolist()

        selected_road = st.selectbox(
            "Select Road",
            road_list
        )

        road_data = latest_records[
            latest_records["road_id"] == selected_road
        ].copy()

        if not road_data.empty:

            row = road_data.iloc[0]

            st.subheader("Latest Available Road Information")

            col1, col2, col3 = st.columns(3)

            col1.metric("Road ID", selected_road)

            col2.metric(
                "Actual Traffic Volume",
                f"{row['traffic_volume']:.0f}"
                if pd.notna(row["traffic_volume"])
                else "Unavailable"
            )

            col3.metric(
                "Average Speed",
                f"{row['avg_speed']:.2f} km/h"
                if "avg_speed" in row and pd.notna(row["avg_speed"])
                else "Unavailable"
            )

            st.write("Latest record:", row["timestamp"])
            st.write("Weather:", row.get("weather_condition", "Unavailable"))

            if st.button("Predict Traffic Volume"):

                missing_columns = [
                    col for col in FEATURE_COLUMNS
                    if col not in road_data.columns
                ]

                if missing_columns:

                    st.error(
                        f"Missing model features: {missing_columns}"
                    )

                else:

                    input_data = road_data[FEATURE_COLUMNS]

                    processed_data = preprocessor.transform(
                        input_data
                    )

                    prediction = model.predict(
                        processed_data
                    )[0]

                    st.success(
                        "Traffic prediction completed successfully!"
                    )

                    st.metric(
                        "Predicted Traffic Volume",
                        f"{prediction:.2f}"
                    )

                    if pd.notna(row["traffic_volume"]):

                        difference = abs(
                            prediction - row["traffic_volume"]
                        )

                        st.write(
                            f"Difference from actual recorded volume: "
                            f"{difference:.2f}"
                        )

                    st.caption(
                        "Prediction generated using the trained "
                        "FlowCast XGBoost model."
                    )

    except Exception as error:

        st.error(f"Unable to load prediction system: {error}")


# ==========================================
# 6. HISTORICAL TRENDS
# ==========================================

elif selected_view == "Historical Trends":

    st.header("Historical Traffic Trends")

    try:

        _, _, history_df = load_prediction_assets()

        history_df = history_df.dropna(
            subset=["timestamp", "traffic_volume"]
        ).copy()

        road_options = ["All Roads"] + sorted(
            history_df["road_id"].unique().tolist()
        )

        selected_road = st.selectbox(
            "Select Road for Historical Analysis",
            road_options
        )

        if selected_road == "All Roads":

            chart_data = (
                history_df.groupby("timestamp")["traffic_volume"]
                .mean()
                .reset_index()
                .sort_values("timestamp")
            )

            chart_title = "Average Traffic Volume Across All Roads"

        else:

            chart_data = history_df[
                history_df["road_id"] == selected_road
            ][
                ["timestamp", "traffic_volume"]
            ].sort_values("timestamp")

            chart_title = f"Traffic Volume - {selected_road}"

        st.subheader(chart_title)

        if not chart_data.empty:

            col1, col2 = st.columns(2)

            col1.metric("Total Records", f"{len(chart_data):,}")

            col2.metric(
                "Average Traffic Volume",
                f"{chart_data['traffic_volume'].mean():.2f}"
            )

            st.line_chart(
                chart_data.set_index("timestamp"),
                y="traffic_volume",
                x_label="Date and Time",
                y_label="Traffic Volume"
            )

            st.caption(
                "Historical traffic data: January to May 2025."
            )

        else:

            st.warning("No historical records available.")

    except Exception as error:

        st.error(f"Unable to display historical trends: {error}")


# ==========================================
# 7. CONGESTION HEATMAP
# ==========================================

elif selected_view == "Congestion Heatmap":

    st.header("Traffic Congestion Heatmap")

    try:

        _, _, heatmap_df = load_prediction_assets()

        heatmap_df = heatmap_df.dropna(
            subset=["timestamp", "traffic_volume"]
        ).copy()

        heatmap_df["Hour"] = heatmap_df["timestamp"].dt.hour

        heatmap_data = (
            heatmap_df.groupby(
                ["road_id", "Hour"]
            )["traffic_volume"]
            .mean()
            .reset_index()
        )

        pivot_data = heatmap_data.pivot(
            index="road_id",
            columns="Hour",
            values="traffic_volume"
        )

        st.subheader("Road-wise Hourly Traffic Intensity")

        fig = px.imshow(
            pivot_data,
            labels={
                "x": "Hour of Day",
                "y": "Road ID",
                "color": "Average Traffic Volume"
            },
            aspect="auto",
            color_continuous_scale="YlOrRd"
        )

        fig.update_layout(
            height=650,
            xaxis_title="Hour of Day",
            yaxis_title="Road ID"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Higher traffic volume indicates higher traffic intensity. "
            "Historical data: January to May 2025."
        )

    except Exception as error:

        st.error(f"Unable to display heatmap: {error}")


# ==========================================
# 8. ROAD COMPARISON
# ==========================================

elif selected_view == "Road Comparison":

    st.header("Road-wise Traffic Comparison")

    try:

        _, _, comparison_df = load_prediction_assets()

        comparison_df = comparison_df.dropna(
            subset=["road_id", "traffic_volume"]
        ).copy()

        road_comparison = (
            comparison_df.groupby("road_id")
            .agg(
                Average_Traffic=("traffic_volume", "mean"),
                Maximum_Traffic=("traffic_volume", "max"),
                Minimum_Traffic=("traffic_volume", "min"),
                Total_Records=("traffic_volume", "count")
            )
            .reset_index()
            .sort_values(
                "Average_Traffic",
                ascending=False
            )
        )

        if not road_comparison.empty:

            highest_road = road_comparison.iloc[0]
            lowest_road = road_comparison.iloc[-1]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Roads",
                f"{len(road_comparison)}"
            )

            col2.metric(
                "Highest Average Traffic",
                highest_road["road_id"],
                f"{highest_road['Average_Traffic']:.2f}"
            )

            col3.metric(
                "Lowest Average Traffic",
                lowest_road["road_id"],
                f"{lowest_road['Average_Traffic']:.2f}"
            )

            st.subheader("Average Traffic Volume by Road")

            fig = px.bar(
                road_comparison,
                x="road_id",
                y="Average_Traffic",
                color="Average_Traffic",
                color_continuous_scale="YlOrRd",
                text_auto=".2f",
                labels={
                    "road_id": "Road ID",
                    "Average_Traffic": "Average Traffic Volume"
                }
            )

            fig.update_layout(
                height=550,
                xaxis_title="Road ID",
                yaxis_title="Average Traffic Volume",
                xaxis_tickangle=-45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Detailed Road Comparison")

            st.dataframe(
                road_comparison.rename(
                    columns={
                        "road_id": "Road ID",
                        "Average_Traffic": "Average Traffic",
                        "Maximum_Traffic": "Maximum Traffic",
                        "Minimum_Traffic": "Minimum Traffic",
                        "Total_Records": "Total Records"
                    }
                ).round(2),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning("No road comparison data available.")

    except Exception as error:

        st.error(f"Unable to display road comparison: {error}")


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

elif selected_view == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write(
        "Performance metrics of trained Classical ML "
        "and Deep Learning models."
    )

    st.subheader("1. Traffic Volume Regression")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", "39.378")
    col2.metric("RMSE", "57.523")
    col3.metric("MAPE", "9.266%")
    col4.metric("R² Score", "0.9597")

    st.divider()

    st.subheader("2. Travel Time Regression")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", "0.4249")
    col2.metric("RMSE", "1.0408")
    col3.metric("MAPE", "9.016%")
    col4.metric("R² Score", "0.8326")

    st.divider()

    st.subheader("3. Congestion Classification")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "87.66%")
    col2.metric("Macro F1-Score", "0.7694")
    col3.metric("ROC-AUC", "0.9751")

    st.warning(
        "Congestion Macro F1 target of 0.80 was not achieved."
    )

    st.divider()

    st.subheader("4. Accident Risk Classification")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "87.52%")
    col2.metric("Macro F1-Score", "0.4823")
    col3.metric("ROC-AUC", "0.5428")

    st.warning(
        "Accident risk ROC-AUC target of 0.75 was not achieved."
    )

    st.divider()

    st.subheader("5. Deep Learning Model Comparison")

    dl_results = pd.DataFrame({
        "Model": ["LSTM", "GRU"],
        "MAE": [44.403290, 42.953156],
        "RMSE": [64.930680, 63.679867],
        "MAPE (%)": [11.591180, 10.800475],
        "R2 Score": [0.950406, 0.952298]
    })

    st.dataframe(
        dl_results.round(4),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        dl_results,
        x="Model",
        y="RMSE",
        color="Model",
        text_auto=".2f",
        title="LSTM vs GRU - RMSE Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Deep Learning models were evaluated on 7,973 May test sequences. "
        "Classical ML and Deep Learning results use different test sample "
        "sets, so direct performance ranking is not a fair comparison."
    )

    st.divider()

    st.subheader("6. Performance Summary")

    performance_summary = pd.DataFrame({
        "Task": [
            "Traffic Volume Regression",
            "Travel Time Regression",
            "Congestion Classification",
            "Accident Risk Classification",
            "Deep Learning - LSTM",
            "Deep Learning - GRU"
        ],
        "Model": [
            "XGBoost", "XGBoost", "XGBoost",
            "XGBoost", "LSTM", "GRU"
        ],
        "Main Result": [
            "MAPE: 9.266%",
            "MAPE: 9.016%",
            "Macro F1: 0.7694",
            "ROC-AUC: 0.5428",
            "RMSE: 64.9307",
            "RMSE: 63.6799"
        ]
    })

    st.dataframe(
        performance_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 10. FEATURE IMPORTANCE
# ==========================================

elif selected_view == "Feature Importance":

    st.header("XGBoost Feature Importance Analysis")

    st.write(
        "This section shows the importance of input features "
        "for the trained traffic volume prediction model."
    )

    try:

        model, preprocessor, _ = load_prediction_assets()

        importance_values = model.feature_importances_

        try:

            feature_names = preprocessor.get_feature_names_out()

        except Exception:

            feature_names = [
                f"Feature {i + 1}"
                for i in range(len(importance_values))
            ]

        if len(feature_names) != len(importance_values):

            feature_names = [
                f"Feature {i + 1}"
                for i in range(len(importance_values))
            ]

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance_values
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        st.subheader("Top 20 Important Features")

        top_features = importance_df.head(20).sort_values(
            "Importance",
            ascending=True
        )

        fig = px.bar(
            top_features,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
            text_auto=".4f"
        )

        fig.update_layout(height=650)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Feature Importance Details")

        st.dataframe(
            importance_df.reset_index(drop=True).round(5),
            use_container_width=True,
            hide_index=True
        )

        most_important = importance_df.iloc[0]

        st.success(
            f"Most important feature: {most_important['Feature']} "
            f"(Score: {most_important['Importance']:.4f})"
        )

        st.caption(
            "Importance scores indicate model contribution, "
            "not causation."
        )

    except Exception as error:

        st.error(
            f"Unable to display feature importance: {error}"
        )


# ==========================================
# 11. FORECAST VISUALIZATION
# ==========================================

elif selected_view == "Forecast Visualization":

    st.header("Traffic Forecast Visualization")

    st.info(
        "This view compares actual historical traffic with model "
        "predictions on available historical records. It is not a "
        "future multi-step forecast."
    )

    try:

        model, preprocessor, forecast_df = load_prediction_assets()

        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in forecast_df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing model features: {missing_columns}"
            )

        else:

            forecast_df = forecast_df.dropna(
                subset=["traffic_volume", "timestamp"]
            ).copy()

            forecast_df = forecast_df.sort_values(
                "timestamp"
            ).tail(5000)

            input_data = forecast_df[FEATURE_COLUMNS]

            processed_data = preprocessor.transform(
                input_data
            )

            forecast_df["Predicted_Traffic"] = model.predict(
                processed_data
            )

            forecast_df["Date"] = (
                forecast_df["timestamp"].dt.date
            )

            daily_forecast = (
                forecast_df.groupby("Date")
                .agg(
                    Actual_Traffic=("traffic_volume", "mean"),
                    Predicted_Traffic=("Predicted_Traffic", "mean")
                )
                .reset_index()
            )

            st.subheader("Actual vs Predicted Traffic")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=daily_forecast["Date"],
                    y=daily_forecast["Actual_Traffic"],
                    mode="lines",
                    name="Actual Traffic"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=daily_forecast["Date"],
                    y=daily_forecast["Predicted_Traffic"],
                    mode="lines",
                    name="Predicted Traffic"
                )
            )

            fig.update_layout(
                height=500,
                xaxis_title="Date",
                yaxis_title="Average Traffic Volume",
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            forecast_mae = (
                forecast_df["traffic_volume"]
                - forecast_df["Predicted_Traffic"]
            ).abs().mean()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Records Compared",
                f"{len(forecast_df):,}"
            )

            col2.metric(
                "Actual Average",
                f"{forecast_df['traffic_volume'].mean():.2f}"
            )

            col3.metric(
                "Prediction MAE",
                f"{forecast_mae:.2f}"
            )

            st.caption(
                "Comparison uses up to the latest 5,000 historical records."
            )

    except Exception as error:

        st.error(
            f"Unable to display forecast visualization: {error}"
        )


# ==========================================
# 12. PREDICTION CONFIDENCE
# ==========================================

elif selected_view == "Prediction Confidence":

    st.header("Prediction Confidence Analysis")

    st.info(
        "This section shows input-data completeness and a historical "
        "MAE-based error reference. It does not calculate a calibrated "
        "statistical confidence interval."
    )

    try:

        model, preprocessor, confidence_df = load_prediction_assets()

        latest_records = (
            confidence_df.sort_values("timestamp")
            .groupby("road_id")
            .tail(1)
            .sort_values("road_id")
        )

        selected_road = st.selectbox(
            "Select Road",
            latest_records["road_id"].tolist(),
            key="confidence_road"
        )

        selected_data = latest_records[
            latest_records["road_id"] == selected_road
        ].copy()

        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in selected_data.columns
        ]

        if missing_columns:

            st.error(
                f"Missing model features: {missing_columns}"
            )

        else:

            input_data = selected_data[FEATURE_COLUMNS]

            available_count = int(
                input_data.notna().sum(axis=1).iloc[0]
            )

            total_count = len(FEATURE_COLUMNS)

            completeness = (
                available_count / total_count
            ) * 100

            processed_data = preprocessor.transform(
                input_data
            )

            prediction = float(
                model.predict(processed_data)[0]
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Traffic",
                f"{prediction:.2f}"
            )

            col2.metric(
                "Input Data Completeness",
                f"{completeness:.1f}%"
            )

            col3.metric(
                "Available Features",
                f"{available_count}/{total_count}"
            )

            st.progress(
                completeness / 100
            )

            st.subheader("Historical MAE-based Error Reference")

            reference_error = 39.378

            lower_value = max(
                0,
                prediction - reference_error
            )

            upper_value = (
                prediction + reference_error
            )

            st.write(
                f"Prediction: **{prediction:.2f}**"
            )

            st.write(
                f"Reference range: **{lower_value:.2f} to {upper_value:.2f}**"
            )

            st.caption(
                "The range is prediction ± historical MAE of 39.378. "
                "It is only an error reference, not a guaranteed range "
                "or statistical confidence interval."
            )

    except Exception as error:

        st.error(
            f"Unable to display prediction analysis: {error}"
        )


# ==========================================
# 13. WEATHER VS TRAFFIC
# ==========================================

elif selected_view == "Weather vs Traffic":

    st.header("Weather vs Traffic Analysis")

    try:

        _, _, weather_df = load_prediction_assets()

        required_columns = [
            "weather_condition",
            "traffic_volume"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in weather_df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing columns: {missing_columns}"
            )

        else:

            weather_df = weather_df.dropna(
                subset=required_columns
            ).copy()

            weather_summary = (
                weather_df.groupby("weather_condition")
                .agg(
                    Average_Traffic=("traffic_volume", "mean"),
                    Maximum_Traffic=("traffic_volume", "max"),
                    Records=("traffic_volume", "count")
                )
                .reset_index()
                .sort_values(
                    "Average_Traffic",
                    ascending=False
                )
            )

            st.subheader(
                "Average Traffic Volume by Weather Condition"
            )

            fig = px.bar(
                weather_summary,
                x="weather_condition",
                y="Average_Traffic",
                color="Average_Traffic",
                color_continuous_scale="YlOrRd",
                text_auto=".2f",
                labels={
                    "weather_condition": "Weather Condition",
                    "Average_Traffic": "Average Traffic Volume"
                }
            )

            fig.update_layout(
                height=500,
                xaxis_title="Weather Condition",
                yaxis_title="Average Traffic Volume"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if "rainfall" in weather_df.columns:

                st.subheader(
                    "Rainfall vs Traffic Volume"
                )

                rainfall_df = weather_df.dropna(
                    subset=["rainfall", "traffic_volume"]
                )

                fig = px.scatter(
                    rainfall_df.sample(
                        min(3000, len(rainfall_df)),
                        random_state=42
                    ),
                    x="rainfall",
                    y="traffic_volume",
                    opacity=0.5,
                    labels={
                        "rainfall": "Rainfall",
                        "traffic_volume": "Traffic Volume"
                    },
                    title="Rainfall vs Traffic Volume"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.subheader("Weather Summary")

            st.dataframe(
                weather_summary.rename(
                    columns={
                        "weather_condition": "Weather Condition",
                        "Average_Traffic": "Average Traffic",
                        "Maximum_Traffic": "Maximum Traffic",
                        "Records": "Total Records"
                    }
                ).round(2),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "This analysis shows historical associations between "
                "weather conditions and traffic volume. It does not "
                "establish that weather caused the traffic changes."
            )

    except Exception as error:

        st.error(
            f"Unable to display weather analysis: {error}"
        )


# ==========================================
# 14. DATA UPLOAD
# ==========================================

elif selected_view == "Data Upload":

    st.header("Data Upload & Validation")
    st.write(
        "Upload a CSV file for validation and optional traffic-volume "
        "prediction. Uploaded files are saved separately; the original "
        "training datasets are never overwritten."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="flowcast_csv_upload"
    )

    if uploaded_file is not None:
        try:
            upload_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(upload_df.head(20), use_container_width=True)

            required_features = set(FEATURE_COLUMNS)
            present_features = required_features.intersection(upload_df.columns)
            missing_features = sorted(required_features - set(upload_df.columns))

            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", f"{len(upload_df):,}")
            col2.metric("Columns", f"{len(upload_df.columns):,}")
            col3.metric("Model Features Found", f"{len(present_features)}/{len(FEATURE_COLUMNS)}")

            if missing_features:
                st.warning(
                    "The uploaded CSV does not contain every model input feature. "
                    "The file can still be saved, but prediction is unavailable."
                )
                with st.expander("Show missing model features"):
                    st.write(missing_features)
            else:
                st.success("All required model input columns are present.")

            if upload_df.empty:
                st.error("The uploaded CSV contains no data rows.")
            else:
                if st.button("Save Uploaded CSV", key="save_flowcast_upload"):
                    upload_dir = BASE_DIR / "data" / "uploads"
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    safe_name = Path(uploaded_file.name).name
                    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
                    destination = upload_dir / f"{Path(safe_name).stem}_{timestamp_tag}.csv"
                    upload_df.to_csv(destination, index=False)
                    st.success(f"File saved successfully: {destination.relative_to(BASE_DIR)}")

                if not missing_features:
                    st.subheader("Optional Traffic Volume Prediction")
                    st.caption(
                        "Prediction uses the currently saved FlowCast model. "
                        "It does not retrain the model."
                    )
                    if st.button("Predict Uploaded Rows", key="predict_uploaded_rows"):
                        try:
                            model, preprocessor, _ = load_prediction_assets()
                            prediction_input = upload_df[FEATURE_COLUMNS].copy()
                            transformed = preprocessor.transform(prediction_input)
                            predictions = model.predict(transformed)
                            result_df = upload_df.copy()
                            result_df["predicted_traffic_volume"] = predictions
                            st.success(f"Predictions generated for {len(result_df):,} rows.")
                            st.dataframe(result_df.head(50), use_container_width=True)
                            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                "Download Predictions CSV",
                                data=csv_bytes,
                                file_name="flowcast_upload_predictions.csv",
                                mime="text/csv"
                            )
                        except Exception as error:
                            st.error(f"Prediction could not be completed: {error}")

        except Exception as error:
            st.error(f"Unable to read or validate the uploaded CSV: {error}")


# ==========================================
# 15. MODEL TRAINING
# ==========================================

elif selected_view == "Model Training":

    st.header("Model Training")
    st.warning(
        "Training can take several minutes and may replace model artifacts. "
        "Do not start training while another training process is running. "
        "Keep a backup of important model files before proceeding."
    )

    training_script = BASE_DIR / "src" / "ml_models.py"

    if training_script.exists():
        st.write("Detected training script:")
        st.code(str(training_script.relative_to(BASE_DIR)))
        st.info(
            "The dashboard can launch the existing classical ML training script. "
            "It does not claim to train every classification, travel-time, or "
            "deep-learning model unless those tasks are implemented in that script."
        )

        confirm_training = st.checkbox(
            "I understand that training may take time and may update model files.",
            key="confirm_flowcast_training"
        )

        if st.button(
            "Start Classical ML Training",
            disabled=not confirm_training,
            key="start_flowcast_training"
        ):
            output_area = st.empty()
            output_area.info("Training started. Please keep this dashboard open...")
            try:
                completed = subprocess.run(
                    [sys.executable, str(training_script)],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    timeout=1800,
                    check=False
                )

                if completed.stdout:
                    st.subheader("Training Output")
                    st.code(completed.stdout[-20000:])
                if completed.stderr:
                    st.subheader("Training Messages / Errors")
                    st.code(completed.stderr[-12000:])

                if completed.returncode == 0:
                    st.success("Training script finished successfully. Verify the generated model and report files.")
                    st.cache_resource.clear()
                else:
                    st.error(f"Training script exited with code {completed.returncode}.")
            except subprocess.TimeoutExpired:
                st.error(
                    "Training exceeded the 30-minute dashboard limit. "
                    "Check the terminal or run the training script manually."
                )
            except Exception as error:
                st.error(f"Unable to start training: {error}")
    else:
        st.error("Training script not found: src/ml_models.py")
        st.caption("Place the verified training script in the project's src folder to enable this action.")


# ==========================================
# 16. REPORTS & INSIGHTS
# ==========================================

elif selected_view == "Reports & Insights":

    st.header("Reports & Insights")
    st.write(
        "Browse and download report files already generated by FlowCast. "
        "This section does not create or modify report contents."
    )

    reports_dir = BASE_DIR / "reports"

    if not reports_dir.exists():
        st.warning("The reports folder was not found.")
    else:
        report_files = sorted(
            path for path in reports_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".csv", ".md", ".txt", ".json"}
        )

        if not report_files:
            st.info("No supported report files were found in the reports folder.")
        else:
            report_options = {
                str(path.relative_to(BASE_DIR)): path
                for path in report_files
            }
            selected_report_name = st.selectbox(
                "Select a report",
                list(report_options.keys()),
                key="flowcast_report_selector"
            )
            selected_report_path = report_options[selected_report_name]
            report_bytes = selected_report_path.read_bytes()

            st.subheader(selected_report_path.name)
            st.caption(f"File size: {len(report_bytes):,} bytes")

            if selected_report_path.suffix.lower() == ".csv":
                try:
                    report_df = pd.read_csv(selected_report_path)
                    st.dataframe(report_df.head(100), use_container_width=True)
                    st.caption(f"Showing up to 100 rows of {len(report_df):,} total rows.")
                except Exception as error:
                    st.warning(f"CSV preview unavailable: {error}")
            elif selected_report_path.suffix.lower() in {".md", ".txt"}:
                try:
                    st.markdown(report_bytes.decode("utf-8", errors="replace")[:30000])
                    if len(report_bytes) > 30000:
                        st.caption("Preview truncated to the first 30,000 characters.")
                except Exception as error:
                    st.warning(f"Text preview unavailable: {error}")
            elif selected_report_path.suffix.lower() == ".json":
                try:
                    st.json(pd.io.json.loads(report_bytes.decode("utf-8")))
                except Exception:
                    st.code(report_bytes.decode("utf-8", errors="replace")[:30000], language="json")

            st.download_button(
                "Download Selected Report",
                data=report_bytes,
                file_name=selected_report_path.name,
                mime="text/csv" if selected_report_path.suffix.lower() == ".csv" else "application/octet-stream",
                key="download_flowcast_report"
            )

            st.divider()
            st.subheader("Available Report Files")
            report_index = pd.DataFrame({
                "Report": [str(path.relative_to(reports_dir)) for path in report_files],
                "Type": [path.suffix.lower().lstrip(".").upper() for path in report_files],
                "Size (KB)": [round(path.stat().st_size / 1024, 2) for path in report_files]
            })
            st.dataframe(report_index, use_container_width=True, hide_index=True)
