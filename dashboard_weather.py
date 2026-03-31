import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import datetime

st.set_page_config(page_title="Weather Dashboard", page_icon="🌦", layout="wide")

@st.cache(allow_output_mutation=True)
def load_data():
    df = pd.read_csv("du_lieu_da_lam_sach.csv")
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df

df = load_data()
season_model = joblib.load('SeasonModel.pkl', mmap_mode='r')
season_scaler = joblib.load('SeasonScaler.pkl', mmap_mode='r')
season_label_encoder = joblib.load('SeasonLabelEncoder.pkl')

modelTemp = joblib.load('TemperatureModel.pkl', mmap_mode='r')
scaler_temp = joblib.load('Scaler_Temperature.pkl', mmap_mode='r')
province_encoder_temp = joblib.load('ProvinceEncoder_Temperature.pkl', mmap_mode='r')


st.markdown("""
    <style>
    .stApp { background: linear-gradient(to bottom right, #e6f2ff, #ffffff); }
    .metric { font-size: 1.2em; font-weight: bold; color: #1f77b4; }
    div[data-baseweb="select"] {max-width: 220px;}
    div[data-baseweb="input"] {max-width: 220px;}
    </style>
""", unsafe_allow_html=True)

st.title("🌦 Weather Analytics Dashboard")
st.markdown("PHÂN TÍCH DỮ LIỆU THỜI TIẾT VIỆT NAM")

from phan_tich_du_lieu import (
    calculate_avg_temp_by_year, calculate_avg_rain_by_year,
    analyze_rain_temperature_correlation
)

page = st.radio("\u200b", ["Tổng quan", "Bộ lọc data", "Phân tích dữ liệu", "Dự đoán"])

if page == "Tổng quan":
    st.subheader("TỔNG QUAN DỮ LIỆU")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🌡️ Nhiệt độ TB", f"{df['temperature'].mean():.2f} °C")
    col2.metric("🌧️Mưa TB", f"{df['rain'].mean():.2f} mm")
    col3.metric("💨 Gió TB", f"{df['wind'].mean():.2f} km/h")
    col4.metric("💧 Độ ẩm TB", f"{df['humidi'].mean():.2f} %")
    col5.metric("🧭 Áp suất khí quyển TB:", f"{df['pressure'].mean():.2f} hPa")

    avg_temp = calculate_avg_temp_by_year(df)
    fig_temp = px.line(avg_temp, x='year', y='temperature', title="XU HƯỚNG NHIỆT ĐỘ TRUNG BÌNH THEO NĂM", markers=True)
    fig_temp.update_traces(line=dict(width=2.5, color='#d62728'), marker=dict(size=7, color='#ff7f0e'))
    st.plotly_chart(fig_temp, use_container_width=True)

    avg_rain = calculate_avg_rain_by_year(df)
    fig_temp = px.line(avg_rain, x='year', y='rain', title='XU HƯỚNG MƯA TRUNG BÌNH THEO NĂM', markers=True)
    fig_temp.update_traces(line=dict(width=2.5, color='#1f77b4'), marker=dict(size=7, color='#808080'))
    st.plotly_chart(fig_temp, use_container_width=True)

    _, corr = analyze_rain_temperature_correlation(df)
    corr_matrix = df.select_dtypes(include='number').corr()
    fig_corr = px.imshow(corr_matrix, text_auto=True, color_continuous_scale='Bluered', title="MA TRẬN TƯƠNG QUAN")
    st.plotly_chart(fig_corr, use_container_width=True)

elif page == "Bộ lọc data":
    st.subheader("BỘ LỌC THUỘC TÍNH DATA")
    column = st.selectbox("\u200b", df.columns)

    with st.expander("☰"):
        sort_type = st.radio("\u200b", ["Mặc định", "Tăng dần", "Giảm dần"])

        dtype = df[column].dtype
        if dtype == 'object':
            values = df[column].unique().tolist()
            selected = st.multiselect("Chọn giá trị:", values, default=values)
            df_filtered = df[df[column].isin(selected)]
        elif pd.api.types.is_numeric_dtype(dtype):
            min_val, max_val = float(df[column].min()), float(df[column].max())
            selected_range = st.slider(f"Khoảng giá trị ({column}):", min_val, max_val, (min_val, max_val))
            df_filtered = df[(df[column] >= selected_range[0]) & (df[column] <= selected_range[1])]
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            min_date, max_date = df[column].min().date(), df[column].max().date()
            date_range = st.date_input("Khoảng ngày:", (min_date, max_date))
            df_filtered = df[(df[column] >= pd.to_datetime(date_range[0])) & (df[column] <= pd.to_datetime(date_range[1]))]
        else:
            df_filtered = df

        if sort_type == "Tăng dần":
            df_filtered = df_filtered.sort_values(column)
        elif sort_type == "Giảm dần":
            df_filtered = df_filtered.sort_values(column, ascending=False)

    st.dataframe(df_filtered.head(100))
    if pd.api.types.is_numeric_dtype(df[column].dtype):
        fig_hist = px.histogram(df_filtered, x=column, nbins=40, title=f"Histogram {column}")
        st.plotly_chart(fig_hist)

elif page == "Phân tích dữ liệu":
    st.subheader("PHÂN TÍCH DỮ LIỆU")
    province = st.selectbox("Chọn tỉnh:", df['province'].unique())
    df_p = df[df['province'] == province]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🌡️ Nhiệt độ TB", f"{df_p['temperature'].mean():.2f} °C")
    col2.metric("🌧️ Mưa TB", f"{df_p['rain'].mean():.2f} mm")
    col3.metric("💨 Gió TB", f"{df_p['wind'].mean():.2f} km/h")
    col4.metric("💧 Độ ẩm TB", f"{df_p['humidi'].mean():.2f} %")
    col5.metric("🧭 Áp suất khí quyển TB:", f"{df['pressure'].mean():.2f} hPa")

    fig_temp_p = px.line(df_p.sort_values('date'), x='date', y='temperature', title=f"Xu hướng nhiệt độ của tỉnh {province}")
    st.plotly_chart(fig_temp_p)

    fig_rain_p = px.bar(df_p.groupby('month')['rain'].mean().reset_index(), x='month', y='rain', title=f"Lượng mưa trung bình theo tháng từ năm 2009 - 2021 của tỉnh {province}")
    st.plotly_chart(fig_rain_p)

    years = sorted(df[df['province'] == province]['year'].unique())
    year_selected = st.selectbox("\u200b", years)
    df_p = df[(df['province'] == province) & (df['year'] == year_selected)]
    df_month_rain = df_p.groupby('month')['rain'].sum().reset_index()
    fig_rain_p = px.bar(df_month_rain, x='month', y='rain', title=f"Lượng mưa theo tháng của tỉnh {province} năm {year_selected}")
    st.plotly_chart(fig_rain_p)

    fig_wind = px.histogram(df_p, x='wind', nbins=30, title="Phân bố gió")
    st.plotly_chart(fig_wind)

elif page == "Dự đoán":
    st.subheader("DỰ ĐOÁN THỜI TIẾT")

    prediction_type = st.selectbox("Chọn loại dự đoán:", ["Dự đoán mùa", "Dự đoán nhiệt độ"])
    mean_min = df['min'].mean()
    mean_max = df['max'].mean()
    mean_day = df['day'].mean()
    mean_month = df['month'].mean()

    if prediction_type == "Dự đoán mùa":
        st.subheader("Dự đoán mùa theo thuộc tính thời tiết")

        wind = st.number_input("Tốc độ gió", value=0.0)
        humidi = st.number_input("Độ ẩm (%)", value=0.0)
        cloud = st.number_input("Mây (%)", value=0.0)
        pressure = st.number_input("Áp suất (hPa)", value=1013.0)

        if st.button("Dự đoán mùa"):
            X_season = pd.DataFrame(
                [[mean_min, mean_max, wind, humidi, cloud, pressure, mean_day, mean_month]],
                columns=["min", "max", "wind", "humidi", "cloud", "pressure", "day", "month"]
            )

            X_season_scaled = season_scaler.transform(X_season)
            season_pred = season_model.predict(X_season_scaled)[0]
            season_result = season_label_encoder.inverse_transform([season_pred])[0]

            st.success(f"🍂 Mùa dự đoán: {season_result}")


    elif prediction_type == "Dự đoán nhiệt độ":
        st.subheader("Dự đoán nhiệt độ")
        province_input3 = st.selectbox("Tỉnh:", df['province'].unique(), key="temp_province")
        wind3 = st.number_input("Tốc độ gió:", key="temp_wind")
        humidi3 = st.number_input("Độ ẩm:", key="temp_humidi")
        cloud3 = st.number_input("Mức độ mây:", key="temp_cloud")
        pressure3 = st.number_input("Áp suất:", key="temp_pressure")
        #min_temp3 = st.number_input("Nhiet do thap nhat:", key="temp_min")
        #max_temp3 = st.number_input("Nhiet do cao nhat:", key="temp_max")

        if st.button("Dự đoán nhiệt độ", key="btn_temp"):
            province_code_temp = province_encoder_temp.transform([province_input3])[0]

            X_temp = pd.DataFrame(
                [[province_code_temp, wind3, 0, humidi3, cloud3, pressure3, pd.Timestamp.today().value // 10 ** 9]],
                columns=['province', 'wind', 'rain', 'humidi', 'cloud', 'pressure', 'date'])

            X_temp_scaled = scaler_temp.transform(X_temp)
            temp_pred = modelTemp.predict(X_temp_scaled)[0]

            st.success(f"🌡️ Nhiệt độ dự đoán: {temp_pred:.2f} °C")
