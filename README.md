# Analisis dan Prediksi Konsumsi Listrik dengan Model LSTM

Proyek ini menganalisis data deret waktu konsumsi listrik dan menggunakan model LSTM (Long Short-Term Memory) untuk prediksi jangka pendek.

## 📁 Struktur File

- `power_consumption_lstm_analysis.ipynb` - Jupyter Notebook dengan analisis lengkap dan pelatihan model
- `streamlit_app.py` - Aplikasi Streamlit untuk deployment dan visualisasi interaktif
- `powerconsumption.csv` - Data konsumsi listrik (interval 10 menit)
- `requirements.txt` - Dependencies Python yang diperlukan

## 🚀 Cara Menggunakan

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Jalankan Jupyter Notebook

Buka dan jalankan notebook `power_consumption_lstm_analysis.ipynb` untuk:
- Memuat dan mempreprocessing data
- Melatih model LSTM
- Mengevaluasi model
- Menyimpan model terlatih (`lstm_model.h5`)

**Catatan**: Pastikan untuk menjalankan notebook terlebih dahulu agar file `lstm_model.h5` tersedia sebelum menjalankan aplikasi Streamlit.

### 3. Deploy ke Streamlit

Jalankan aplikasi Streamlit:

```bash
streamlit run streamlit_app.py
```

Aplikasi akan terbuka di browser dengan alamat `http://localhost:8501`

## 📊 Fitur Aplikasi Streamlit

1. **Data Overview**: Statistik dan visualisasi data konsumsi listrik
2. **Prediksi Test Set**: Evaluasi performa model pada data uji dengan metrik RMSE dan MAE
3. **Prediksi 24 Jam**: Prediksi iteratif konsumsi listrik untuk jam-jam ke depan
4. **Informasi Model**: Detail tentang arsitektur model dan preprocessing

## 📝 Persyaratan Model

- **Look Back**: 24 jam (menggunakan 24 jam data sebelumnya untuk prediksi)
- **Resampling**: Data di-resample dari interval 10 menit menjadi per jam
- **Normalisasi**: MinMaxScaler (0-1)
- **Split Data**: 80% training, 20% testing

## 🔧 Model Architecture

- **Layer 1**: LSTM dengan 50 units (return_sequences=False)
- **Layer 2**: Dense layer dengan 1 unit (output)
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error
- **Epochs**: 10

## 📈 Output

Notebook akan menghasilkan:
- Model terlatih: `lstm_model.h5`
- File prediksi: `prediksi_24jam_kedepan.csv`
- Visualisasi training history
- Visualisasi prediksi vs aktual
- Metrik evaluasi (RMSE, MAE)

## ⚠️ Catatan Penting

1. Pastikan file `powerconsumption.csv` berada di direktori yang sama dengan notebook dan aplikasi Streamlit
2. Jalankan notebook terlebih dahulu untuk menghasilkan `lstm_model.h5`
3. Aplikasi Streamlit memerlukan model yang sudah terlatih untuk berfungsi

