import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score
import joblib
from sklearn.svm import SVC


def train_random_season_model(csv_path='du_lieu_da_lam_sach.csv', model_path='SeasonModel.pkl'):
    df = pd.read_csv(csv_path)
    print(df.head(100))
    print(df.info())
    print('Số lượng tỉnh:', df['province'].nunique())
    print('Danh sách các tỉnh:', df['province'].unique())

    df = df.sort_values('date').reset_index(drop=True)
    print(df)

    le_season = LabelEncoder()
    df['season'] = le_season.fit_transform(df['season'])

    X = df[["min", "max", "wind", "humidi", "cloud", "pressure", "day", "month"]]
    Y = df['season']

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test) # Bien doi cua bo test dua tren thong ke cua bo train

    print("Mot so ket qua mau:")
    clf = SVC()
    clf.fit(X_train[:2000], Y_train[:2000])
    y_predict = clf.predict(X_test[:10])
    y_predict_text = le_season.inverse_transform(y_predict)
    y_test_text = le_season.inverse_transform(Y_test[:10])

    for i, j in zip(y_predict_text, y_test_text):
        print("Du doan:", i, " Thuc te:", j)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, Y_train)

    y_pred = model.predict(X_test)

    joblib.dump(model, model_path)
    joblib.dump(scaler, 'SeasonScaler.pkl')
    joblib.dump(le_season, 'SeasonLabelEncoder.pkl')

    print("Ket qua danh gia mo hinh")
    print("Accuracy:", accuracy_score(Y_test, y_pred))
    print("Precision {}".format(precision_score(Y_test, y_pred)))
    print("Recall {}".format(recall_score(Y_test, y_pred)))
    print("F1 {}".format(f1_score(Y_test, y_pred)))

    # print(classification_report(Y_test, y_pred))

