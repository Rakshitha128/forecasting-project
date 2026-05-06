from flask import Flask, jsonify
from src.preprocess import load_data
from src.features import create_features
from src.train_models import (
    train_sarima,
    train_prophet,
    train_xgboost,
    evaluate_model,
    forecast_model
)

app = Flask(__name__)

# Run forecast directly when opening browser
@app.route('/')
def home():
    return forecast()

@app.route('/forecast', methods=['GET'])
def forecast():
    df = load_data('data/data.xlsx')

    results = {}

    for state in df['state'].unique():
        state_df = df[df['state'] == state].copy()

        state_df = create_features(state_df)

        
        if len(state_df) < 50:
            continue

        models = {}

        
        sarima = train_sarima(state_df)
        prophet = train_prophet(state_df)
        xgb = train_xgboost(state_df)

        
        if sarima:
            models["SARIMA"] = evaluate_model(sarima, state_df, "SARIMA")

        if prophet:
            models["PROPHET"] = evaluate_model(prophet, state_df, "PROPHET")

        if xgb:
            models["XGBOOST"] = evaluate_model(xgb, state_df, "XGBOOST")

        if not models:
            continue

        
        best_model_name = min(models, key=models.get)

        if best_model_name == "SARIMA":
            best_model = sarima
        elif best_model_name == "PROPHET":
            best_model = prophet
        else:
            best_model = xgb

       
        preds = forecast_model(best_model, state_df, best_model_name)

        
        results[state] = {
            "best_model": best_model_name,
            "mae": float(models[best_model_name]),
            "forecast": [float(x) for x in preds]
        }

    return jsonify(results)


if __name__ == '__main__':
    app.run(debug=True)