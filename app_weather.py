import streamlit as st
import joblib
import pandas as pd

modelLuongMua = joblib.load('RainRandomForestRegressor.pkl')
modelThoiTiet = joblib.load('WeatherRandomForestClassifier.pkl')
province_encoder_rain = joblib.load('ProvinceEncoder_Rain.pkl')
province_encoder_weather = joblib.load('ProvinceEncoder_Weather.pkl')
weather_encoder = joblib.load('WeatherLabelEncoder.pkl')
df = pd.read_csv('du_lieu_da_lam_sach.csv')

st.title("🌦 Ứng Dụng Dự Báo Thời Tiết")
st.write("Nhập thông tin thời tiết để dự đoán lượng mưa và loại thời tiết:")

province = st.selectbox("Nhập tên Tỉnh Thành", df['province'].unique())
wind = st.number_input("Tốc độ gió (km/h)")
humidi = st.number_input("Độ ẩm (%)")
cloud = st.number_input("Mức độ mây (%)")
pressure = st.number_input("Áp suất (hPa)")
date = st.date_input("Ngày dự báo")
month = date.month

if st.button("Dự đoán"):
    # Encode province theo model Rain
    province_code_rain = province_encoder_rain.transform([province])[0]
    # Encode province theo model Weather
    province_code_weather = province_encoder_weather.transform([province])[0]

    X_rain = pd.DataFrame([[province_code_rain, wind, humidi, cloud, pressure, month]],
                          columns=['province', 'wind', 'humidi', 'cloud', 'pressure', 'month'])
    y_predLuongMua = modelLuongMua.predict(X_rain)[0]

    X_weather = pd.DataFrame([[province_code_weather, wind, humidi, cloud, pressure, month]],
                             columns=['province', 'wind', 'humidi', 'cloud', 'pressure', 'month'])
    y_predThoiTiet_code = modelThoiTiet.predict(X_weather)[0]
    y_predThoiTiet = weather_encoder.inverse_transform([y_predThoiTiet_code])[0]

    st.success(f"🌧 Dự đoán lượng mưa: {y_predLuongMua:.2f} mm")
    st.info(f"☀️ Thời tiết dự đoán: {y_predThoiTiet}")
