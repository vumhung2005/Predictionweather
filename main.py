import pandas as pd

from lam_sach_va_chuan_hoa_du_lieu import load_and_clean_data
from phan_tich_du_lieu import (calculate_avg_temp_by_year,analyze_rain_temperature_correlation,calculate_avg_rain_by_year)
from du_doan_luong_mua_va_thoi_tiet import (train_random_forest_model, randomForestRegression, train_type_weather)
from du_doan_theo_mua import train_random_season_model
from du_doan_nhiet_do import train_random_temperature_model

df = load_and_clean_data("weather.csv")
df.to_csv("du_lieu_da_lam_sach.csv", index=False, encoding='utf-8-sig')

avg_temp_by_year = calculate_avg_temp_by_year(df)
print("1. Trung bình nhiệt độ theo năm:")
print(avg_temp_by_year.to_string(index=False))

avg_rain_by_year = calculate_avg_rain_by_year(df)
print("2. Trung bình lượng mưa theo năm:")
print(avg_rain_by_year.to_string(index=False))

rain_by_temp, corr = analyze_rain_temperature_correlation(df)
print("Tương quan lượng mưa và nhiệt độ:")
print(rain_by_temp)
print("Hệ số tương quan:", corr)

print("3. Huấn luyện mô hình dự đoán")
train_random_forest_model(csv_path="du_lieu_da_lam_sach.csv")
randomForestRegression(csv_path="du_lieu_da_lam_sach.csv")
train_type_weather(csv_path="du_lieu_da_lam_sach.csv")
train_random_season_model(csv_path="du_lieu_da_lam_sach.csv", model_path="SeasonModel.pkl")
train_random_temperature_model(csv_path="du_lieu_da_lam_sach.csv", model_path="TemperatureModel.pkl")

# Chạy Streamlit (nếu cần)
# import os
# os.system("streamlit run dashboard_weather.py")
