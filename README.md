<p align="center">
  <h1 align="center">📦 Delivery Cost Prediction</h1>
  <p align="center">
    <strong>Sistem Prediksi Biaya Pengiriman Berbasis Machine Learning & Deep Learning</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
    <img src="https://img.shields.io/badge/scikit--learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
    <img src="https://img.shields.io/badge/PyTorch-Latest-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  </p>
</p>

---

## 📋 Daftar Isi

- [Tentang Proyek](#-tentang-proyek)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Arsitektur Proyek](#-arsitektur-proyek)
- [Metodologi](#-metodologi)
  - [Tahap 1: Strategic Analytics & Problem Statement](#tahap-1-strategic-analytics--problem-statement)
  - [Tahap 2: Data Preprocessing & Pipeline](#tahap-2-data-preprocessing--pipeline)
  - [Tahap 3: Exploratory Data Insights & Pemodelan ML](#tahap-3-exploratory-data-insights--pemodelan-ml)
  - [Tahap 4: Optimasi Model (Deep Learning)](#tahap-4-optimasi-model-deep-learning)
  - [Tahap 5: Deployment & Dokumentasi](#tahap-5-deployment--dokumentasi)
- [Hasil Evaluasi Model](#-hasil-evaluasi-model)
- [Instalasi & Menjalankan Aplikasi](#-instalasi--menjalankan-aplikasi)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Sumber](#-sumber)

---

## 🎯 Tentang Proyek

Proyek ini bertujuan untuk membangun **sistem prediksi biaya pengiriman (delivery cost)** menggunakan pendekatan **Machine Learning** dan **Deep Learning**. Sistem ini mampu memperkirakan biaya pengiriman secara instan berdasarkan parameter-parameter yang diketahui sebelum pengiriman dilakukan, seperti jarak, berat paket, jenis paket, wilayah, mode pengiriman, dan kondisi cuaca.

Aplikasi ini dilengkapi dengan antarmuka web interaktif berbasis **Streamlit** sehingga pengguna dapat dengan mudah memasukkan data pengiriman dan mendapatkan estimasi biaya secara real-time.

---

## 🧩 Problem Statement

Berdasarkan prinsip **Strategic Analytics & Business Applications**, proyek ini merumuskan dua pertanyaan utama:

1. **Faktor apa saja yang paling memengaruhi biaya pengiriman (`delivery_cost`)?**
2. **Seberapa akurat model prediksi biaya pengiriman berdasarkan faktor-faktor yang ada?**

Tujuan akhirnya adalah menyusun **strategi berbasis data** yang membantu perusahaan logistik dalam melakukan estimasi biaya pengiriman secara cepat, konsisten, dan akurat.

---

## 📊 Dataset

| Atribut | Detail |
|---|---|
| **Nama Dataset** | Delivery Logistics |
| **Jumlah Data** | 25,000 records |
| **Jumlah Fitur** | 15 kolom |
| **Missing Values** | Tidak ada |
| **Duplikat** | Tidak ada |

### Deskripsi Kolom

| Kolom | Tipe | Deskripsi |
|---|---|---|
| `delivery_id` | float | ID unik pengiriman |
| `delivery_partner` | string | Mitra pengiriman (Delhivery, DHL, dll.) |
| `package_type` | string | Jenis paket (Electronics, Groceries, dll.) |
| `vehicle_type` | string | Jenis kendaraan (Bike, Truck, EV Van, dll.) |
| `delivery_mode` | string | Mode pengiriman (Standard, Express, Same Day, Two Day) |
| `region` | string | Wilayah pengiriman (North, South, East, West, Central) |
| `weather_condition` | string | Kondisi cuaca (Clear, Rainy, Foggy, Stormy, Hot, Cold) |
| `distance_km` | float | Jarak pengiriman (km) |
| `package_weight_kg` | float | Berat paket (kg) |
| `delivery_time_hours` | datetime | Waktu pengiriman aktual |
| `expected_time_hours` | datetime | Waktu pengiriman yang diharapkan |
| `delayed` | string | Status keterlambatan (Yes/No) |
| `delivery_status` | string | Status pengiriman (Delivered, Failed, Delayed) |
| `delivery_rating` | int | Rating pengiriman (1–5) |
| `delivery_cost` | float | **Biaya pengiriman (Target Variable)** |

### Statistik Deskriptif

| Statistik | `distance_km` | `package_weight_kg` | `delivery_rating` | `delivery_cost` |
|---|---|---|---|---|
| **Mean** | 150.39 | — | 3.67 | 864.94 |
| **Std** | 86.41 | — | 1.15 | 435.71 |
| **Min** | 3.60 | — | 1 | 95.67 |
| **Max** | 297.10 | — | 5 | 1,632.72 |

---

## 🏗️ Arsitektur Proyek

```
📦 exam/
├── 📄 app.py                        # Aplikasi Streamlit (Web UI)
├── 📄 requirements.txt              # Daftar dependensi Python
├── 📄 README.md                     # Dokumentasi proyek
├── 📄 task.md                       # Deskripsi tugas
├── 📂 data/
│   ├── 📂 raw/
│   │   └── Delivery_Logistics.csv   # Dataset mentah (25,000 records)
│   ├── 📂 machine_learning/
│   │   ├── X_train.csv              # Fitur training set (80%)
│   │   ├── X_test.csv               # Fitur test set (20%)
│   │   ├── y_train.csv              # Target training set
│   │   └── y_test.csv               # Target test set
│   └── 📂 deep_learning/
│       ├── train_dl.csv             # Training set DL (80%)
│       ├── val_dl.csv               # Validation set DL (10%)
│       └── test_dl.csv              # Test set DL (10%)
├── 📂 model/
│   ├── 📂 machine_learning/
│   │   └── RF_model.pkl             # Model Random Forest (Pipeline)
│   └── 📂 deep_learning/
│       ├── DNN_model.pth            # Model Deep Neural Network
│       └── scaler.pkl               # StandardScaler untuk DNN
├── 📂 notebook/
│   ├── exam.ipynb                   # Notebook analisis & eksperimen
│   └── checkpoint.pt                # Checkpoint training DNN
└── 📂 venv/                         # Virtual environment
```

---

## 🔬 Metodologi

### Tahap 1: Strategic Analytics & Problem Statement

- Mendefinisikan masalah bisnis yang relevan dalam domain logistik
- Merumuskan bagaimana model/analisis data dapat menyusun strategi berbasis data
- Fokus pada prediksi **biaya pengiriman** sebagai target variabel

### Tahap 2: Data Preprocessing & Pipeline

#### 2.1 Eksplorasi Data Awal
- Pengecekan missing values → **Tidak ditemukan** nilai null pada seluruh kolom
- Pengecekan duplikasi → **Tidak ditemukan** data duplikat
- Konversi tipe data (datetime, encoding kategorikal)

#### 2.2 Deteksi dan Penanganan Outlier

| Kolom | Jumlah Outlier | Keputusan |
|---|---|---|
| `delivery_time_hours` | 203 | **Dipertahankan** — outlier alami dari pengiriman jarak jauh (250-300 km) |
| `delivery_status` | 6,669 | **Diabaikan** — variabel kategorikal, IQR tidak sesuai |
| Kolom lainnya | 0 | Tidak ada outlier |

#### 2.3 Pipeline Transformasi Data

Pipeline otomatis dibuat untuk memproses data baru (inference):
- **Manual Mapping** untuk `package_type` (9 kategori) dan `delivery_mode` (4 kategori)
- **LabelEncoder** untuk `region` dan `weather_condition`
- Pembersihan spasi tersembunyi menggunakan `.strip()`

### Tahap 3: Exploratory Data Insights & Pemodelan ML

#### 3.1 Analisis Korelasi

Hasil analisis korelasi terhadap `delivery_cost`:
- **`distance_km`** → Korelasi **0.99** (pengaruh paling besar)
- **`package_weight_kg`** → Pengaruh moderat
- **`delivery_mode`** → Pengaruh moderat

#### 3.2 Variance Inflation Factor (VIF)

| Fitur | VIF | Status |
|---|---|---|
| `distance_km` | 3.29 | ✅ Dipertahankan |
| `package_weight_kg` | 3.25 | ✅ Dipertahankan |
| `package_type` | 2.86 | ✅ Dipertahankan |
| `weather_condition` | 2.70 | ✅ Dipertahankan |
| `region` | 2.59 | ✅ Dipertahankan |
| `delivery_mode` | 2.48 | ✅ Dipertahankan |

> Seluruh fitur memiliki VIF < 5, tidak ada masalah multikolinearitas.

#### 3.3 Seleksi Fitur

**Fitur yang Digunakan:**
- `distance_km`, `package_weight_kg`, `package_type`, `weather_condition`, `region`, `delivery_mode`

**Fitur yang Dihapus:**
- `delivery_id` — hanya identitas unik, tidak prediktif
- `delivery_partner`, `vehicle_type` — korelasi sangat rendah terhadap target
- `delivery_time_hours`, `expected_time_hours`, `delayed`, `delivery_status`, `delivery_rating` — informasi post-delivery, berpotensi **data leakage**

#### 3.4 Model Random Forest Regressor

- **Algoritma:** Random Forest Regressor
- **Estimators:** 200 pohon keputusan
- **Data Split:** 80% Training / 20% Testing
- **Preprocessing:** Pipeline + ColumnTransformer + FunctionTransformer
- **Cross Validation:** 5-Fold

### Tahap 4: Optimasi Model (Deep Learning)

#### 4.1 Arsitektur Deep Neural Network (DNN)

```
Input (6 fitur)
    → Linear(128) + ReLU
    → Linear(64) + ReLU
    → Linear(32) + ReLU
    → Linear(1) [Output]
```

- **Framework:** PyTorch
- **Optimizer:** Adam (lr=0.001)
- **Loss Function:** MSELoss
- **Batch Size:** 64
- **Max Epochs:** 100
- **Early Stopping Patience:** 11
- **Scaling:** StandardScaler
- **Data Split:** 80% Train / 10% Validation / 10% Test
- **Cross Validation:** 5-Fold dengan shuffle

#### 4.2 Proses Training DNN

- Model terbaik disimpan pada **Epoch 96** (Val Loss: 11.82)
- Training berjalan hingga epoch 100 (Early Stopping belum tercapai)
- Pola training stabil, tidak ada indikasi overfitting signifikan

### Tahap 5: Deployment & Dokumentasi

- Deployment menggunakan **Streamlit** sebagai web interface
- Model Random Forest dipilih untuk deployment karena performa terbaik
- Dokumentasi lengkap dalam README dan notebook Jupyter

---

## 📈 Hasil Evaluasi Model

### Perbandingan Performa

| Metrik Evaluasi | Random Forest 🏆 | Deep Neural Network |
|---|---|---|
| **R² Score** | **0.99996** | 0.9999 |
| **MAE** | **2.0733** | 2.2355 |
| **RMSE** | **2.8997** | 3.5025 |
| **Cross Validation R²** | 0.999953 – 0.999959 | Konsisten 0.9999 |
| **Waktu Training** | ⚡ Sangat Cepat | 🐢 Lebih Lama |
| **Kebutuhan Resource** | 💚 Rendah | 🔴 Tinggi (GPU) |
| **Interpretabilitas** | 📊 Tinggi | ⚫ Rendah |

### Kesimpulan Pemilihan Model

> **Random Forest Regressor** dipilih sebagai model terbaik untuk kasus prediksi biaya pengiriman ini.

**Alasan:**
- Menghasilkan nilai **MAE dan RMSE yang lebih rendah** dibandingkan DNN
- Waktu pelatihan **jauh lebih cepat**, tidak memerlukan GPU
- Lebih **mudah diinterpretasikan** (feature importance)
- Sangat cocok untuk **data tabular terstruktur** seperti data logistik
- Tahan terhadap **noise dan outlier**
- Tidak sensitif terhadap **multikolinearitas**

---

## 🚀 Instalasi & Menjalankan Aplikasi

### Prasyarat

- Python 3.11+
- pip (Python package manager)

### Langkah Instalasi

```bash
# 1. Clone atau masuk ke direktori proyek
cd exam

# 2. Buat virtual environment
python -m venv venv

# 3. Aktifkan virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install dependensi
pip install -r requirements.txt

# 5. (Opsional) Untuk GPU support PyTorch:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

### Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka secara otomatis di browser pada `http://localhost:8501`.

### Cara Penggunaan

1. Masukkan **jarak pengiriman** (km) dan **berat paket** (kg)
2. Pilih **mode pengiriman**, **jenis paket**, **wilayah**, dan **kondisi cuaca**
3. Klik tombol **🚀 Predict Delivery Cost**
4. Hasil estimasi biaya akan ditampilkan secara instan

---

## 🛠️ Teknologi yang Digunakan

| Kategori | Teknologi |
|---|---|
| **Bahasa Pemrograman** | Python 3.11 |
| **Data Processing** | Pandas, NumPy |
| **Visualisasi** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn (Random Forest, Pipeline, Cross Validation) |
| **Deep Learning** | PyTorch (DNN, Early Stopping) |
| **Statistik** | Statsmodels (VIF) |
| **Web Framework** | Streamlit |
| **Model Serialization** | Joblib |
| **Environment** | python-dotenv |


---

<p align="center">
  <sub>Made with ❤️ — Bootcamp Data Science Exam Project</sub>
</p>
