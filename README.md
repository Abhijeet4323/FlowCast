# FlowCast – Smart Traffic Flow Prediction System

## 1. Project Overview

FlowCast is a Machine Learning-based Smart Traffic Flow Prediction System designed to analyze historical traffic data and predict traffic volume.

The project uses traffic sensor data, weather information, and calendar events to understand traffic patterns and support traffic analysis.

## 2. Project Objectives

- Predict traffic volume using Machine Learning.
- Analyze traffic congestion levels.
- Estimate travel time.
- Identify accident risk patterns.
- Study the relationship between weather and traffic.
- Visualize traffic patterns through an interactive dashboard.

## 3. Technologies Used

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- XGBoost
- PyTorch
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Jupyter Notebook
- Joblib
- Pytest

## 4. Machine Learning Models

### Classical Machine Learning

- Linear Regression
- Decision Tree
- Random Forest
- Support Vector Regression
- XGBoost

### Deep Learning

- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)

## 5. Dataset Information

The project uses three main datasets:

- Traffic Sensor Log
- Weather Observations
- Calendar Events

After data cleaning, the traffic dataset contains 175,997 records.

## 6. Model Performance

### Traffic Volume Prediction – XGBoost

| Metric | Result |
|---|---:|
| MAE | 39.378 |
| RMSE | 57.523 |
| MAPE | 9.266% |
| R² Score | 0.9597 |

### Travel Time Prediction – XGBoost

| Metric | Result |
|---|---:|
| MAE | 0.4249 |
| RMSE | 1.0408 |
| MAPE | 9.016% |
| R² Score | 0.8326 |

### Traffic Volume – Matched Test Sample Comparison

All three models were evaluated on the same 7,973 May test samples.

| Model | MAE | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|
| XGBoost | 39.1425 | 56.9932 | 9.2827% | 0.9618 |
| LSTM | 44.4033 | 64.9307 | 11.5912% | 0.9504 |
| GRU | 42.9532 | 63.6799 | 10.8005% | 0.9523 |

XGBoost achieved the best results across all four evaluation metrics on this matched test set.

**Evaluation Note:** The test samples are identical, but the training periods for XGBoost and the deep learning models differ. Therefore, this comparison is based on identical test samples, not identical training conditions.

## 7. Streamlit Dashboard

FlowCast provides nine dashboard views:

1. Live Prediction
2. Historical Trends
3. Congestion Heatmap
4. Road Comparison
5. Model Performance
6. Feature Importance
7. Forecast Visualization
8. Prediction Confidence
9. Weather vs Traffic

**Note:** The current prediction dashboard uses historical traffic records. It is not connected to a real-time traffic sensor feed.

## 8. Project Structure

```text
FlowCast/
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cleaning.ipynb
│   └── 03_modelling.ipynb
│
├── src/
│   ├── ingest.py
│   ├── clean.py
│   ├── features.py
│   ├── ml_models.py
│   ├── classification_models.py
│   └── travel_time_model.py
│
├── models/
├── reports/
├── dashboard/
│   └── app.py
│
├── tests/
│   ├── test_flowcast.py
│   └── test_inference_speed.py
│
├── requirements.txt
├── config.yaml
└── README.md
```

## 9. How to Run the Dashboard

Open the project folder in VS Code.

Activate the virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

Run the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal.

## 10. Testing and Performance Validation

Automated testing was performed using Pytest.

### Automated Testing Results

| Test | Result |
|---|---|
| Processed dataset exists | PASSED |
| Dataset loads | PASSED |
| Required columns exist | PASSED |
| Model files exist | PASSED |
| Model loads | PASSED |
| Model prediction | PASSED |

**Total automated tests: 6/6 passed.**

Run automated tests using:

```powershell
python -m pytest tests/test_flowcast.py -v
```

### Batch Inference Speed Test

| Parameter | Result |
|---|---:|
| Batch size | 1,000 records |
| Inference time | 0.0933 seconds |
| Target time | 30 seconds |
| Result | PASSED |

Run the speed test using:

```powershell
python -m pytest tests/test_inference_speed.py -v -s
```

The measured time includes preprocessing and prediction for the 1,000-record batch on the local environment.

## 11. Project Limitations

- Real-time traffic sensor integration is not currently available.
- Congestion classification has not yet achieved the target Macro-F1 score of 0.80.
- Accident risk classification has not yet achieved the target ROC-AUC score of 0.75.
- XGBoost and deep learning models were trained using different training periods, even though their matched test samples are identical.
- The current dashboard does not provide a connected real-time traffic feed.

## 12. Conclusion

FlowCast demonstrates the use of Machine Learning and Deep Learning techniques for traffic analysis and prediction. It combines data preprocessing, feature engineering, model development, evaluation, automated testing, and interactive visualization in one project.

**Project Name:** FlowCast – Smart Traffic Flow Prediction System

**Domain:** Artificial Intelligence and Machine Learning