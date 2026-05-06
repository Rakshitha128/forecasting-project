def create_features(df):
    df['lag_1'] = df['sales'].shift(1)
    df['lag_7'] = df['sales'].shift(7)
    df['lag_30'] = df['sales'].shift(30)

    df['rolling_mean'] = df['sales'].rolling(7).mean()
    df['rolling_std'] = df['sales'].rolling(7).std()

    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month

    df = df.dropna()

    return df