import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_random_temperature_model(csv_path='du_lieu_da_lam_sach.csv', model_path='RandomTemperatureRegressor.pkl'):
    print("Dự đoán nhiệt độ")
    df = pd.read_csv(csv_path)
    le = LabelEncoder()
    df['province'] = le.fit_transform(df['province'])
    # Chuyển cột ngày sang dạng timestamp (số giây)
    if df['date'].dtype == 'object':
        df['date'] = pd.to_datetime(df['date'], errors='coerce').astype('int64') // 10 ** 9

    X = df[['province', 'wind', 'rain', 'humidi', 'cloud', 'pressure', 'date']]
    y = df['temperature']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestRegressor(random_state=42, n_estimators=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    joblib.dump(model, model_path)
    joblib.dump(scaler, 'Scaler_Temperature.pkl')
    joblib.dump(le, 'ProvinceEncoder_Temperature.pkl')

    joblib.dump(model, model_path)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nKet qua danh gia mo hinh")
    print("MSE:", mse)
    print("R² Score:", r2)
    print("\nMot so ket qua du doan")
    for i in range(min(10, len(y_test))):
        print(f"Thực tế: {y_test.iloc[i]:.2f} °C   --->   Dự đoán: {y_pred[i]:.2f} °C")

    results_df = pd.DataFrame({
        'Thuc_te(°C)': y_test.reset_index(drop=True),
        'Du_doan(°C)': y_pred
    })