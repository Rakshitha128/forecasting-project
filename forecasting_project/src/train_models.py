import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

# ---------------- SARIMA ----------------
def train_sarima(df):
    try:
        model = SARIMAX(
            df['sales'],
            order=(1,1,1),
            seasonal_order=(1,1,1,7),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        model_fit = model.fit(disp=False)
        return model_fit
    except:
        return None

# ---------------- PROPHET ----------------
def train_prophet(df):
    try:
        prophet_df = df[['date', 'sales']].rename(columns={
            'date': 'ds',
            'sales': 'y'
        })

        model = Prophet()
        model.fit(prophet_df)

        return model
    except:
        return None

# ---------------- XGBOOST ----------------
def train_xgboost(df):
    try:
        features = [
            'lag_1', 'lag_7', 'lag_30',
            'rolling_mean', 'rolling_std',
            'day_of_week', 'month'
        ]

        X = df[features]
        y = df['sales']

        model = XGBRegressor(n_estimators=100)
        model.fit(X, y)

        return model
    except:
        return None

# ---------------- EVALUATION ----------------
def evaluate_model(model, df, model_type):
    try:
        train = df[:-10]
        test = df[-10:]

        if model_type == "SARIMA":
            preds = model.forecast(len(test))

        elif model_type == "PROPHET":
            future = model.make_future_dataframe(periods=10)
            forecast = model.predict(future)
            preds = forecast['yhat'].tail(10).values

        elif model_type == "XGBOOST":
            features = [
                'lag_1', 'lag_7', 'lag_30',
                'rolling_mean', 'rolling_std',
                'day_of_week', 'month'
            ]
            preds = model.predict(test[features])

        error = mean_absolute_error(test['sales'], preds)
        return error

    except:
        return np.inf

# ---------------- FORECAST ----------------
def forecast_model(model, df, model_type):
    try:
        if model_type == "SARIMA":
            return model.forecast(56)

        elif model_type == "PROPHET":
            future = model.make_future_dataframe(periods=56)
            forecast = model.predict(future)
            return forecast['yhat'].tail(56).values

        elif model_type == "XGBOOST":
            preds = []
            temp_df = df.copy()

            for _ in range(56):
                row = temp_df.iloc[-1:].copy()

                features = [
                    'lag_1', 'lag_7', 'lag_30',
                    'rolling_mean', 'rolling_std',
                    'day_of_week', 'month'
                ]

                pred = model.predict(row[features])[0]
                preds.append(pred)

                new_row = row.copy()
                new_row['sales'] = pred
                new_row['date'] = new_row['date'] + pd.Timedelta(days=1)

                temp_df = pd.concat([temp_df, new_row])

            return preds

    except:
        return None