# Robot Quality Prediction – Khai phá dữ liệu cảm biến và dự đoán PASS/FAIL bằng Machine Learning (Streamlit)

Bài kiểm tra môn **Máy học và ứng dụng**. Dự án dự đoán chất lượng robot (**Pass / Fail**) từ 6 thông số cảm biến khi kiểm định, so sánh **Logistic Regression** với **Random Forest**, và trình bày toàn bộ quy trình trên giao diện web **Streamlit** gồm 8 chức năng.

![Infographic trang 1](docs/infographic_trang1.png)

---

## 👥 Sinh viên thực hiện

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |

## 🧩 Sơ đồ khối hệ thống

```mermaid
flowchart LR
    X[("📊 robot_quality_dataset.xlsx<br/>500 mẫu · 6 cảm biến + Quality")]
    E["🔍 Khai_pha_data.py<br/>khám phá dữ liệu (console)"]
    subgraph APP["🖥️ app.py – Streamlit, 8 chức năng"]
        C["🧹 Làm sạch<br/>drop_duplicates · dropna"] --> L["LabelEncoder<br/>Fail = 0 · Pass = 1"] --> S["Chia 80/20<br/>stratify · random_state=42"]
        S --> LR["📈 Logistic Regression<br/>max_iter=1000"]
        S --> RF["🌲 Random Forest<br/>100 cây"]
        LR & RF --> M["Accuracy · Precision · Recall · F1<br/>ma trận nhầm lẫn"] --> CMP["⚖️ So sánh<br/>chọn mô hình tốt hơn"] --> P["🔮 Dự đoán mẫu mới<br/>nhãn + xác suất"]
    end
    X --> E
    X --> C

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class X store
    class E,C,L,S,LR,RF,M,CMP proc
    class P out
    style APP fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Đầu vào / cảm biến · 🟩 Vi điều khiển / bộ điều khiển · 🟨 Truyền thông · 🟪 Xử lý / AI · 🩵 Lưu trữ / Cloud · 🟥 Đầu ra / cơ cấu chấp hành</sub>

## 1. 📊 Dữ liệu & tiền xử lý

### 1.1 Bộ dữ liệu `robot_quality_dataset.xlsx` (có trong repo)

| Cột | Ý nghĩa | Đơn vị | Khoảng giá trị | Trung bình |
|---|---|---|---|---|
| `Temperature` | Nhiệt độ robot | °C | 22,6 – 90,0 | 55,1 |
| `Voltage` | Điện áp nguồn | V | 18,6 – 29,3 | 24,06 |
| `Current` | Dòng điện | A | 1,5 – 8,1 | 5,13 |
| `Speed` | Tốc độ động cơ | rpm | 800 – 2.298 | 1.508 |
| `Vibration` | Độ rung | mm/s | 0,5 – 6,1 | 2,99 |
| `Noise` | Tiếng ồn | dB | 36,1 – 91,4 | 60,2 |
| `Quality` | **Nhãn** kiểm định | — | `Fail` **308** (61,6 %) · `Pass` **192** (38,4 %) | — |

- **500 mẫu × 7 cột**. Mình đã kiểm tra file: **0 ô thiếu, 0 dòng trùng**.
- Giá trị trung bình của hai lớp gần như trùng nhau (Voltage 24,06 so với 24,06; Speed 1.514 so với 1.499), nên ranh giới Pass/Fail **không tách được bằng một ngưỡng tuyến tính đơn giản**.
- Thang đo các cột chênh nhau rất lớn: Speed khoảng 1.500, còn Vibration khoảng 3.
- ⚠️ **5/6 cột số được lưu trong Excel dưới dạng chữ (text)**: Temperature, Voltage, Current, Vibration, Noise. Chỉ `Speed` là ô kiểu số. Mình kiểm tra trực tiếp trong `xl/worksheets/sheet1.xml`: 2.500 ô này đều là chuỗi như `"59.97"` (xem Nhược điểm 11).

### 1.2 Các bước tiền xử lý (`app.py`)

```mermaid
flowchart LR
    X0["📥 robot_quality_dataset.xlsx<br/>500 × 7<br/>6 cảm biến + Quality"] --> L["📖 pd.read_excel<br/>@st.cache_data"]
    subgraph CLEAN["🧹 Làm sạch"]
        D1["♻️ drop_duplicates<br/>500 → 500"] --> D2["🕳️ dropna<br/>500 → 500"]
    end
    subgraph ENC["🔤 Mã hoá & tách"]
        E["LabelEncoder<br/>Fail → 0 · Pass → 1"] --> XY["X: 6 cột số<br/>y: Quality"]
    end
    SP["✂️ train_test_split<br/>80/20 · stratify · seed 42<br/>400 train · 100 test"]
    subgraph MOD["🧠 Mô hình (không chuẩn hoá)"]
        LR["Logistic Regression"]
        RF["Random Forest 100 cây"]
    end
    Y["🎯 PASS / FAIL<br/>+ xác suất"]
    L --> D1
    D2 --> E
    XY --> SP --> LR & RF --> Y
    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class X0 input
    class L,D1,D2,E,XY,SP comm
    class LR,RF proc
    class Y out
    style CLEAN fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style ENC fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style MOD fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Dữ liệu vào · 🟨 Tiền xử lý · 🟪 Trích đặc trưng / mô hình · 🩵 Lưu trữ · 🟥 Đầu ra</sub>

| # | Việc làm | Code | Lý do | Kết quả trên dữ liệu này |
|:-:|---|---|---|---|
| 1 | Đọc Excel, lưu cache | `pd.read_excel(engine="openpyxl")` + `@st.cache_data` | Không đọc lại file mỗi lần giao diện tải lại | 500 × 7 · 5 cột cảm biến có kiểu **chuỗi** (object), chưa được đổi sang số |
| 2 | **Xoá dòng trùng** | `drop_duplicates()` | Dòng lặp làm mô hình "học thuộc" và có thể lọt sang cả train lẫn test | 500 → 500 (không có dòng trùng) |
| 3 | **Xoá dòng thiếu** | `dropna()` | LogisticRegression/RandomForest của sklearn không nhận giá trị NaN | 500 → 500 (không có ô thiếu) |
| 4 | **Mã hoá nhãn** | `LabelEncoder().fit_transform(Quality)` | Mô hình cần nhãn dạng số; thứ tự theo bảng chữ cái | `Fail` = 0, `Pass` = 1 |
| 5 | Tách đặc trưng / nhãn | `X = drop("Quality")`, `y = Quality` | 6 cảm biến là đầu vào, chất lượng là đầu ra | X: 500 × 6 |
| 6 | **Chia 80/20 có phân tầng** | `train_test_split(test_size=0.2, stratify=y, random_state=42)` | Giữ tỉ lệ 61,6 / 38,4 ở cả 2 tập vì dữ liệu lệch lớp | 400 train · 100 test (62 Fail / 38 Pass) |
| — | Chuẩn hoá | *Không có* | Random Forest không cần; Logistic Regression **cần** nhưng chưa làm (Nhược điểm 2) | — |

### 1.3 🎯 Đầu vào → đầu ra

| Thành phần | Mô tả |
|---|---|
| **Đầu vào** | Vector **6 số** đo từ cảm biến: nhiệt độ, điện áp, dòng điện, tốc độ, độ rung, tiếng ồn (đơn vị gốc, chưa chuẩn hoá) |
| **Đầu ra** | Nhãn **PASS / FAIL** và xác suất của nhãn đó (`predict_proba`) |

**Vì sao dùng cả 6 cột:**
- Bộ dữ liệu chỉ có 6 đại lượng đo, và mỗi đại lượng đều liên quan đến tình trạng robot (quá nhiệt, sụt áp, quá dòng, sai tốc, rung, ồn). Random Forest cho thấy **cả 6 đều có đóng góp** (độ quan trọng 0,07–0,37, mục 3), nên không cột nào bị loại.
- Đầu ra chỉ có 2 lớp vì nhãn `Quality` chỉ có Pass và Fail.

## 2. Quy trình
1. **`Khai_pha_data.py`**: khám phá dữ liệu trên console. In 5 dòng đầu và cuối, số mẫu, số thuộc tính, kiểu dữ liệu, `info()`, dữ liệu thiếu, dữ liệu trùng, thống kê mô tả, phân bố và tỉ lệ % Pass/Fail.
2. **`app.py`**: ứng dụng Streamlit có menu ở thanh bên:

| Mục | Nội dung |
|---|---|
| 1. Xem dữ liệu | Bảng dữ liệu, kiểu dữ liệu, dữ liệu thiếu, thống kê mô tả |
| 2. Làm sạch | `drop_duplicates()` và `dropna()`, hiển thị số lượng trước và sau |
| 3. Train | `LabelEncoder` (Fail = 0, Pass = 1), chia **80/20 có `stratify`**, `random_state=42` |
| 4. Logistic Regression | `max_iter=1000`. Accuracy, Precision, Recall, F1, ma trận nhầm lẫn (heatmap) |
| 5. Random Forest | 100 cây. Các chỉ số tương tự mục 4 |
| 6. Dự đoán tập test | Bảng giá trị thực tế, dự đoán LR, dự đoán RF |
| 7. So sánh | Bảng và biểu đồ cột 4 chỉ số, tự kết luận mô hình tốt hơn kèm giải thích |
| 8. Dự đoán mẫu mới | Form nhập 6 thông số (mặc định là giá trị trung bình), chọn mô hình có accuracy cao hơn, trả về nhãn và xác suất |

## 3. Kết quả (tập test 100 mẫu; lớp dương tính là Pass)

| Mô hình | Accuracy | Precision | Recall | F1 | Ma trận nhầm lẫn [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| Logistic Regression | 0.59 | 0.385 | 0.132 | 0.196 | [[54, 8], [33, 5]] |
| **Random Forest** | **0.95** | **0.946** | **0.921** | **0.933** | [[60, 2], [3, 35]] |

Mình kiểm tra thêm bằng **5-fold cross-validation** (không có trong code): LR đạt 0.592, **RF đạt 0.968**. Kết quả của Random Forest ổn định, không phải do may mắn khi chia dữ liệu.

- **Logistic Regression ≈ mức "đoán toàn Fail" (61.6 %)**: mô hình tuyến tính gần như không học được gì từ dữ liệu này.
- **Random Forest** nắm được quan hệ phi tuyến. Độ quan trọng đặc trưng: **Voltage 0.37**, Speed 0.21, Temperature 0.13, Noise 0.12, Current 0.11, Vibration 0.07. Voltage quan trọng nhất dù trung bình của hai lớp bằng nhau, cho thấy chất lượng phụ thuộc vào việc điện áp **nằm trong một khoảng**, không phải lớn hay nhỏ.

Infographic tóm tắt kết quả: [`docs/infographic_trang2.png`](docs/infographic_trang2.png).

## 4. Cài đặt và chạy

```bash
pip install -r requirements.txt
streamlit run app.py
python Khai_pha_data.py     # sửa đường dẫn file Excel ở đầu file thành "robot_quality_dataset.xlsx"
```

## 5. Ưu điểm
- Quy trình đầy đủ: khám phá → làm sạch → huấn luyện → đánh giá → so sánh → dự đoán mẫu mới, trình bày trực quan trên web.
- Chia dữ liệu **có phân tầng (stratify)** cho dữ liệu lệch lớp. Báo đủ 4 chỉ số kèm ma trận nhầm lẫn.
- So sánh mô hình tuyến tính với mô hình phi tuyến, thấy rõ lợi thế của Random Forest (0.95 so với 0.59).
- Form dự đoán có giá trị mặc định hợp lý (trung bình), trả cả xác suất. `@st.cache_data` giúp không phải đọc lại Excel mỗi lần thao tác.

## 6. Nhược điểm / hạn chế
1. **Huấn luyện lại cả hai mô hình mỗi lần giao diện tải lại** (mỗi lần chọn menu hay bấm nút), vì phần train nằm ở cấp module và không được cache.
2. **Logistic Regression chưa chuẩn hoá đặc trưng.** Speed (~1500) lớn hơn Vibration (~3) hàng trăm lần, làm hội tụ kém và bất lợi cho LR. So sánh vì vậy chưa thật công bằng.
3. Chỉ dùng **một lần chia train/test**. Không có cross-validation, không tối ưu siêu tham số (số cây, độ sâu, C).
4. Precision/Recall tính cho lớp **Pass**. Trong kiểm định chất lượng, điều quan trọng là **bắt được robot lỗi (Fail)**, nhưng recall của lớp Fail không được báo riêng.
5. Mô hình tốt nhất được **chọn theo accuracy trên chính tập test**. Không lưu mô hình ra file.
6. Form dự đoán **không giới hạn khoảng giá trị đầu vào**, nên người dùng có thể nhập giá trị phi thực tế mà mô hình vẫn trả kết quả.
7. Phần giải thích ở mục "So sánh" là văn bản soạn sẵn. Ví dụ câu "Random Forest giảm overfitting" luôn hiển thị, không dựa trên số liệu thực tế.
8. `Khai_pha_data.py` dùng đường dẫn tuyệt đối tới thư mục khác (`MachineLearning_Test`).
9. **Không tạo đặc trưng "độ lệch khỏi giá trị định mức"**: Voltage là đặc trưng quan trọng nhất nhưng trung bình của hai lớp bằng nhau, tức chất lượng phụ thuộc vào việc điện áp **nằm trong một khoảng** (mục 3). Một đặc trưng như `|Voltage − 24|` (tương tự cho Speed, Temperature) sẽ giúp cả Logistic Regression học được quy luật này. Hiện code đưa thẳng 6 giá trị thô vào mô hình.
10. **Không có bước kiểm tra ngoại lai hay miền giá trị vật lý**: `drop_duplicates` và `dropna` không loại được số đo sai (cảm biến lỗi, nhập nhầm đơn vị). Dữ liệu hiện tại sạch nên chưa gây lỗi, nhưng khi dùng dữ liệu thật thì cần thêm bước này.
11. **Thiếu bước ép kiểu số**: 5 cột cảm biến được lưu trong Excel dưới dạng chữ, nên pandas đọc thành kiểu chuỗi. Khi huấn luyện, sklearn tự đổi chuỗi sang số nên mô hình vẫn chạy. Nhưng các thao tác pandas thì không: `describe()` (mục 1 của app và `Khai_pha_data.py`) chỉ thống kê được cột `Speed`, và `clean_df[c].mean()` dùng làm giá trị mặc định ở mục 8 có thể báo `TypeError` với pandas 2.x. Cách sửa: thêm `df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")` ngay sau khi đọc file, rồi mới `dropna()`.

## 7. Hướng khắc phục & tối ưu
- Đưa phần huấn luyện vào hàm có `@st.cache_resource`. Lưu và nạp mô hình bằng `joblib`.
- Dùng `Pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))`. Thử thêm đặc trưng bậc 2 hoặc khoảng (ví dụ |Voltage − 24|) để mô hình tuyến tính học được ranh giới.
- Dùng `StratifiedKFold` + `GridSearchCV`/`RandomizedSearchCV` cho Random Forest. Thử thêm Gradient Boosting (XGBoost/LightGBM).
- Báo cáo `classification_report` cho cả hai lớp, ROC-AUC, PR-AUC. Chọn **ngưỡng xác suất** ưu tiên recall của lớp Fail.
- Thêm **giải thích mô hình**: feature importance, permutation importance, SHAP, biểu đồ partial dependence. Kiểm tra và cảnh báo khi đầu vào nằm ngoài miền dữ liệu.
- Mở rộng thành dashboard giám sát chất lượng theo thời gian thực: nhận dữ liệu cảm biến qua MQTT và lưu lịch sử dự đoán.

## 🔐 Lỗ hổng còn tồn tại & hướng khắc phục (dành cho người tải về sử dụng)

> Đánh giá tĩnh mã nguồn ngày 13/12/2026. Dự án phục vụ **học tập**, chưa được kiểm thử bảo mật để dùng trong môi trường thật. Nếu tải về sử dụng, hãy đọc bảng dưới và khắc phục các mục 🔴 trước khi triển khai.

| # | Lỗ hổng | Vị trí | Mức | Rủi ro | Cách khắc phục |
|:-:|---|---|:-:|---|---|
| 1 | Streamlit lắng nghe trên mọi địa chỉ mạng | `streamlit run …` (mặc định) | 🟠 Trung bình | Ai cùng mạng LAN mở được địa chỉ *Network URL* là dùng được giao diện, không cần đăng nhập | Chạy `streamlit run app.py --server.address 127.0.0.1`; nếu cần chia sẻ, đặt sau reverse proxy có đăng nhập |
| 2 | Mô hình dự đoán PASS/FAIL dùng để ra quyết định chất lượng | `app.py` | 🟠 Trung bình | Dữ liệu ít (tập test 100 mẫu) → dự đoán sai có thể cho qua robot lỗi | Chỉ dùng tham khảo; luôn kiểm tra thực tế trước khi ra quyết định |
| 3 | Đường dẫn tuyệt đối viết cứng (`C:\…`) | `Khai_pha_data.py` | 🟡 Thấp | Chạy trên máy khác sẽ lỗi, hoặc ghi/ghi đè file vào thư mục ngoài ý muốn nếu thư mục đó tồn tại | Đổi sang đường dẫn tương đối theo thư mục dự án (`pathlib.Path(__file__).parent`) hoặc tham số dòng lệnh |
| 4 | Thư viện không ghim phiên bản | `requirements.txt` | 🟡 Thấp | Cài vào thời điểm khác có thể kéo bản mới không tương thích hoặc bản đã bị lỗi bảo mật | Tạo môi trường ảo (`python -m venv .venv`), cài rồi `pip freeze > requirements.lock`; kiểm tra bằng `pip-audit` |

### ✅ Checklist trước khi chạy

- [ ] Chạy từ thư mục gốc repo (file `robot_quality_dataset.xlsx`).
- [ ] Chạy Streamlit ở `127.0.0.1`.

---
*Bài kiểm tra môn Máy học và ứng dụng · Python, pandas, scikit-learn, Streamlit, seaborn.*
