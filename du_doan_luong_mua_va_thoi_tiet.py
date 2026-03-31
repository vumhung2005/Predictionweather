import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import joblib

def train_random_forest_model(csv_path='du_lieu_da_lam_sach.csv', model_path='RainRandomForestRegressor.pkl'):
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    encoder = LabelEncoder()
    df['province'] = encoder.fit_transform(df['province'])
    df['wind_d'] = encoder.fit_transform(df['wind_d'])
    df['weather'] = encoder.fit_transform(df['weather'])

    X = df[['province','max', 'min', 'wind', 'wind_d','humidi', 'cloud', 'pressure','temperature', 'month']]
    Y = df['rain']

    model = RandomForestRegressor(random_state=42)
    model.fit(X, Y)
    importance = pd.DataFrame({
        'Feature':  X.columns,
        'Correlation': model.feature_importances_
    })

    joblib.dump(model, 'RainRandomForestRegressor.pkl')
    joblib.dump(encoder, 'ProvinceEncoder_Rain.pkl')
    joblib.dump(StandardScaler().fit(X), 'Scaler_Rain.pkl')


def randomForestRegression(csv_path='du_lieu_da_lam_sach.csv'):
    df = pd.read_csv(csv_path)

    # Encode province
    province_encoder = LabelEncoder()
    df['province'] = province_encoder.fit_transform(df['province'])

    X = df[['province', 'wind', 'humidi', 'cloud', 'pressure', 'month']]
    y = df['rain']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(random_state=42, n_estimators=200)
    model.fit(X_train_scaled, y_train)

    # Lưu model, scaler, encoder
    joblib.dump(model, 'RainRandomForestRegressor.pkl')
    joblib.dump(scaler, 'Scaler_Rain.pkl')
    joblib.dump(province_encoder, 'ProvinceEncoder_Rain.pkl')

    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nKet qua danh gia mo hinh")
    print("Mean Squared Error (MSE):", mse)
    print("R² Score:", r2)
    print("\nMot so ket qua du doan mau")
    for i in range(min(10, len(y_test))):
        print(f"Thực tế: {y_test.iloc[i]:.2f} mm   --->   Dự đoán: {y_pred[i]:.2f} mm")


def train_type_weather(csv_path='du_lieu_da_lam_sach.csv'):
    df = pd.read_csv(csv_path)

    # Encode province và weather
    province_encoder = LabelEncoder()
    df['province'] = province_encoder.fit_transform(df['province'])

    weather_encoder = LabelEncoder()
    df['weather'] = weather_encoder.fit_transform(df['weather'])

    X = df[['province', 'wind', 'humidi', 'cloud', 'pressure', 'month']]
    y = df['weather']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=212)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(random_state=42, n_estimators=200)
    model.fit(X_train_scaled, y_train)

    # Lưu model, scaler, encoder
    joblib.dump(model, 'WeatherRandomForestClassifier.pkl')
    joblib.dump(scaler, 'Scaler_Weather.pkl')
    joblib.dump(province_encoder, 'ProvinceEncoder_Weather.pkl')
    joblib.dump(weather_encoder, 'WeatherLabelEncoder.pkl')

    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("MSE:", mse)
    print("R² Score:", r2)
    for i in range(min(10, len(y_test))):
        print(
            f"Weather thật: {weather_encoder.inverse_transform([y_test.iloc[i]])[0]}  --->  Weather dự đoán: {weather_encoder.inverse_transform([y_pred[i]])[0]}")
