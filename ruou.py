from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def doc_du_lieu(duong_dan, cot_dau_vao, cot_can_du_doan, mau_moi):
    data = pd.read_csv(duong_dan)
    X = data[cot_dau_vao]
    y = data[cot_can_du_doan]
    mau = pd.DataFrame([mau_moi], columns=cot_dau_vao)
    return X, y, mau


def chay_hoi_quy_tuyen_tinh(duong_dan, cot_dau_vao, cot_can_du_doan, mau_moi):
    X, y, mau = doc_du_lieu(duong_dan, cot_dau_vao, cot_can_du_doan, mau_moi)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression().fit(X_train, y_train)
    diem_r2 = r2_score(y_test, model.predict(X_test))
    model.fit(X, y)
    return model.predict(mau)[0], diem_r2


def chay_phan_loai(duong_dan, cot_dau_vao, cot_nhan, mau_moi, loai_model):
    X, y, mau = doc_du_lieu(duong_dan, cot_dau_vao, cot_nhan, mau_moi)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_pipeline(StandardScaler(), loai_model)
    model.fit(X_train, y_train)
    do_chinh_xac = accuracy_score(y_test, model.predict(X_test))
    model.fit(X, y)
    return model.predict(mau)[0], do_chinh_xac


if __name__ == "__main__":
    thu_muc = Path(__file__).resolve().parent
    duong_dan = thu_muc / "wine_quality.csv"

    # Các đặc tính hóa học dùng làm đầu vào cho cả ba thuật toán.
    cot_dau_vao = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ]
    # Một mẫu rượu mới; thay các số này để dự đoán mẫu khác.
    mau_ruou_moi = {
        "fixed acidity": 7.4,
        "volatile acidity": 0.7,
        "citric acid": 0.0,
        "residual sugar": 1.9,
        "chlorides": 0.076,
        "free sulfur dioxide": 11.0,
        "total sulfur dioxide": 34.0,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4,
    }

    # 1. HỒI QUY TUYẾN TÍNH
    # Dùng khi cần dự đoán một con số: ở đây là điểm chất lượng (quality).
    diem_chat_luong, r2 = chay_hoi_quy_tuyen_tinh(
        duong_dan, cot_dau_vao, "quality", mau_ruou_moi
    )
    print(
        f"1. Hồi quy tuyến tính: điểm quality dự đoán "
        f"{diem_chat_luong:.2f} (R²={r2:.2f})"
    )

    # 2. HỒI QUY LOGISTIC
    # Dùng khi cần chọn một nhãn/lớp: ở đây là rượu đỏ (do) hoặc trắng (trang).
    loai_logistic, acc_logistic = chay_phan_loai(
        duong_dan,
        cot_dau_vao,
        "loai_ruou",
        mau_ruou_moi,
        LogisticRegression(max_iter=1000),
    )
    print(
        f"2. Hồi quy logistic: dự đoán rượu {loai_logistic} "
        f"(độ chính xác={acc_logistic:.1%})"
    )

    # 3. MẠNG PERCEPTRON (MLP)
    # Cũng phân loại đỏ/trắng, nhưng học qua một lớp nơ-ron ẩn.
    loai_perceptron, acc_perceptron = chay_phan_loai(
        duong_dan,
        cot_dau_vao,
        "loai_ruou",
        mau_ruou_moi,
        MLPClassifier(hidden_layer_sizes=(16,), max_iter=1000, random_state=42),
    )
    print(
        f"3. Mạng perceptron: dự đoán rượu {loai_perceptron} "
        f"(độ chính xác={acc_perceptron:.1%})"
    )
