import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================================
# CẤU HÌNH GIAO DIỆN
# =====================================================

st.set_page_config(
    page_title="Robot Quality Prediction",
    layout="wide"
)

st.title("🤖 Dự đoán chất lượng Robot")

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_excel(
        "robot_quality_dataset.xlsx",
        engine="openpyxl"
    )

    return df

df = load_data()

# =====================================================
# MENU
# =====================================================

menu = st.sidebar.selectbox(
    "Chọn chức năng",
    [
        "1. Xem dữ liệu",
        "2. Làm sạch dữ liệu",
        "3. Train mô hình",
        "4. Logistic Regression",
        "5. Random Forest",
        "6. Dự đoán trên tập Test",
        "7. So sánh mô hình",
        "8. Dự đoán mẫu mới"
    ]
)

# =====================================================
# LÀM SẠCH DỮ LIỆU
# =====================================================

clean_df = df.copy()

clean_df = clean_df.drop_duplicates()

clean_df = clean_df.dropna()

# =====================================================
# MÃ HÓA NHÃN
# =====================================================

encoder = LabelEncoder()

clean_df["Quality"] = encoder.fit_transform(
    clean_df["Quality"]
)

# =====================================================
# CHIA DỮ LIỆU
# =====================================================

X = clean_df.drop("Quality", axis=1)

y = clean_df["Quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    shuffle=True,
    stratify=y
)

# =====================================================
# LOGISTIC REGRESSION
# =====================================================

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

# =====================================================
# RANDOM FOREST
# =====================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

# =====================================================
# HÀM TÍNH CHỈ SỐ
# =====================================================

def calculate_metrics(y_true, y_pred):

    acc = accuracy_score(y_true, y_pred)

    pre = precision_score(y_true, y_pred)

    rec = recall_score(y_true, y_pred)

    f1 = f1_score(y_true, y_pred)

    return acc, pre, rec, f1

# =====================================================
# 1. XEM DỮ LIỆU
# =====================================================

if menu == "1. Xem dữ liệu":

    st.header("📊 Dataset")

    st.dataframe(df)

    st.subheader("Thông tin")

    st.write("Số lượng mẫu:", df.shape[0])

    st.write("Số lượng thuộc tính:", df.shape[1])

    st.write("Tên các thuộc tính:")

    st.write(df.columns.tolist())

    st.subheader("Kiểu dữ liệu")
    st.write(df.dtypes)

    st.subheader("Dữ liệu thiếu (số lượng per cột)")
    st.write(df.isnull().sum())

    st.subheader("Thống kê mô tả")
    st.write(df.describe(include='all'))

# =====================================================
# 2. LÀM SẠCH DỮ LIỆU
# =====================================================

elif menu == "2. Làm sạch dữ liệu":

    st.header("🧹 Làm sạch dữ liệu")

    st.subheader("Dữ liệu thiếu")

    st.write(df.isnull().sum())

    st.subheader("Dữ liệu trùng lặp")

    st.write(df.duplicated().sum())

    st.success("Đã loại bỏ dữ liệu thiếu và dữ liệu trùng lặp")

    st.dataframe(clean_df.head())

# =====================================================
# 3. TRAIN
# =====================================================

elif menu == "3. Train mô hình":

    st.header("🚀 Train Model")

    st.write("Train Size:", X_train.shape)

    st.write("Test Size:", X_test.shape)

    st.success("Logistic Regression đã train thành công")

    st.success("Random Forest đã train thành công")

# =====================================================
# 4. LOGISTIC REGRESSION
# =====================================================

elif menu == "4. Logistic Regression":

    st.header("📈 Logistic Regression")

    acc, pre, rec, f1 = calculate_metrics(
        y_test,
        y_pred_lr
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", round(acc,4))
        st.metric("Precision", round(pre,4))

    with col2:
        st.metric("Recall", round(rec,4))
        st.metric("F1 Score", round(f1,4))

    cm = confusion_matrix(
        y_test,
        y_pred_lr
    )

    fig, ax = plt.subplots(figsize=(6,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("Confusion Matrix")

    st.pyplot(fig)

# =====================================================
# 5. RANDOM FOREST
# =====================================================

elif menu == "5. Random Forest":

    st.header("🌲 Random Forest")

    acc, pre, rec, f1 = calculate_metrics(
        y_test,
        y_pred_rf
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", round(acc,4))
        st.metric("Precision", round(pre,4))

    with col2:
        st.metric("Recall", round(rec,4))
        st.metric("F1 Score", round(f1,4))

    cm = confusion_matrix(
        y_test,
        y_pred_rf
    )

    fig, ax = plt.subplots(figsize=(6,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens"
    )

    plt.title("Confusion Matrix")

    st.pyplot(fig)

# =====================================================
# 6. DỰ ĐOÁN
# =====================================================

elif menu == "6. Dự đoán trên tập Test":

    st.header("🔍 Kết quả dự đoán")

    result = pd.DataFrame({

        "Actual": y_test.values,

        "Logistic_Predict": y_pred_lr,

        "RandomForest_Predict": y_pred_rf

    })

    st.dataframe(result)

# =====================================================
# 7. SO SÁNH
# =====================================================

elif menu == "7. So sánh mô hình":

    st.header("🏆 So sánh mô hình")

    lr_acc, lr_pre, lr_rec, lr_f1 = calculate_metrics(
        y_test,
        y_pred_lr
    )

    rf_acc, rf_pre, rf_rec, rf_f1 = calculate_metrics(
        y_test,
        y_pred_rf
    )

    compare_df = pd.DataFrame({

        "Model":[
            "Logistic Regression",
            "Random Forest"
        ],

        "Accuracy":[
            lr_acc,
            rf_acc
        ],

        "Precision":[
            lr_pre,
            rf_pre
        ],

        "Recall":[
            lr_rec,
            rf_rec
        ],

        "F1 Score":[
            lr_f1,
            rf_f1
        ]
    })

    st.dataframe(compare_df)

    st.subheader("Biểu đồ so sánh")

    st.bar_chart(
        compare_df.set_index("Model")
    )

    if rf_acc > lr_acc:

        st.success(
            "Mô hình tốt nhất: Random Forest"
        )

        st.markdown("""
### Giải thích

- Random Forest kết hợp nhiều cây quyết định.
- Giảm hiện tượng overfitting.
- Khả năng tổng quát hóa tốt hơn.
- Accuracy và F1-score cao hơn.

### Kết luận

Chọn Random Forest làm mô hình tối ưu.
""")

    else:

        st.success(
            "Mô hình tốt nhất: Logistic Regression"
        )

        st.markdown("""
### Giải thích

- Dữ liệu có tính tuyến tính cao.
- Logistic Regression học tốt trên dữ liệu hiện tại.
- Accuracy và F1-score cao hơn.

### Kết luận

Chọn Logistic Regression làm mô hình tối ưu.
""")


# =====================================================
# 8. DỰ ĐOÁN MẪU MỚI
# =====================================================

elif menu == "8. Dự đoán mẫu mới":

    st.header("🧪 Dự đoán mẫu mới")

    st.write("Nhập các thông số để dự đoán Quality (Pass/Fail):")

    # Use the feature columns from the prepared dataset (X)
    feature_cols = X.columns.tolist()

    # Default values: use dataset means when available
    defaults = {c: float(clean_df[c].mean()) for c in feature_cols}

    user_input = {}

    with st.form(key='predict_form'):
        for c in feature_cols:
            user_input[c] = st.number_input(
                label=c,
                value=defaults.get(c, 0.0),
                format="%.5f"
            )
        submitted = st.form_submit_button("Dự đoán")

    if submitted:

        input_df = pd.DataFrame([user_input], columns=feature_cols)

        # Choose best model based on accuracy on test set
        lr_acc, _, _, _ = calculate_metrics(y_test, y_pred_lr)
        rf_acc, _, _, _ = calculate_metrics(y_test, y_pred_rf)

        if rf_acc > lr_acc:
            best_model = rf_model
            st.write("Chọn mô hình: Random Forest")
        else:
            best_model = lr_model
            st.write("Chọn mô hình: Logistic Regression")

        pred = best_model.predict(input_df)

        try:
            proba = best_model.predict_proba(input_df)
        except Exception:
            proba = None

        label = encoder.inverse_transform(pred)[0]

        st.subheader("Kết quả dự đoán")
        st.write("Dự đoán Quality:", label)

        if proba is not None:
            # show probability for predicted class
            class_index = int(pred[0])
            st.write("Xác suất:", float(proba[0][class_index]))