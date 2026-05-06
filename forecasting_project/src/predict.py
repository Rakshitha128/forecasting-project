def forecast_sarima(model, steps=56):
    return model.forecast(steps)

def forecast_prophet(model):
    future = model.make_future_dataframe(periods=56)
    forecast = model.predict(future)
    return forecast.tail(56)['yhat']