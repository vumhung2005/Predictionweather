import pandas as pd
def calculate_avg_temp_by_year(df):
    avg_temp_by_year = (df.groupby('year')['temperature'].mean().round(2).reset_index())
    return avg_temp_by_year

def calculate_avg_rain_by_year(df):
    avg_rain_by_year = (df.groupby('year')['rain'].mean().round(2).reset_index())
    return avg_rain_by_year

def analyze_rain_temperature_correlation(df):
    df['temp_group'] = (df['temperature'].round(1) * 2).round() / 2
    rain_by_temp = (df.groupby('temp_group', as_index=False).agg(mean_rain=('rain', 'mean'), count=('rain', 'count')))
    rain_by_temp = rain_by_temp[rain_by_temp['count'] >= 5]
    rain_by_temp['mean_rain'] = rain_by_temp['mean_rain'].round(3)
    # Tính tương quan giữa nhiệt độ và lượng mưa
    corr = df['temperature'].corr(df['rain'])
    return rain_by_temp, corr