import pandas as pd
def load_and_clean_data(file_path):
    print("Đang đọc file weather.csv...")
    df = pd.read_csv(file_path, low_memory=False)
    print("Dữ liệu gốc:")
    print(df.head())
    print('Số lượng tỉnh:', df['province'].nunique())
    print('Danh sách các tỉnh ban đầu:', df['province'].unique())
    df.drop(df[df['province'] == 'Hanoi'].index, inplace=True)
    print('Số lượng tỉnh:', df['province'].nunique())
    print('Danh sách các tỉnh sau khi xóa tỉnh trùng lắp:', df['province'].unique())


    print("\nKiểm tra dữ liệu bị thiếu:")
    missing_data = df.isnull().sum()
    print(missing_data[missing_data > 0])

    # Điền giá trị thiếu bằng trung bình (chỉ cột số)
    numeric_cols = df.select_dtypes(include='number').columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    df.dropna(thresh=len(df.columns) * 0.7, inplace=True)

    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Tính nhiệt độ trung bình và năm (liên quan đến chuẩn hóa dữ liệu)
    df['temperature'] = (df['max'] + df['min']) / 2
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day

    print("\nDữ liệu sau khi làm sạch và chuẩn hóa:")
    print(df.head())

    return df