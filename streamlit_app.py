"""
Streamlit App untuk Prediksi Konsumsi Listrik menggunakan Model LSTM
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi matplotlib untuk Streamlit
plt.style.use('default')

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Konsumsi Listrik LSTM",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Fungsi untuk memuat dan mempreprocess data
@st.cache_data
def load_and_preprocess_data():
    """Memuat dan mempreprocess data konsumsi listrik"""
    # Muat data
    df = pd.read_csv('powerconsumption.csv')
    
    # Konversi datetime
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df = df.set_index('Datetime')
    
    # Handle missing values
    df = df.fillna(df.mean())
    
    # Pilih target column
    target_column = 'PowerConsumption_Zone1'
    df_target = df[[target_column]]
    
    # Resample ke hourly
    df_hourly = df_target.resample('H').mean()
    
    # Normalisasi
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(df_hourly)
    
    return df_hourly, data_scaled, scaler, target_column

# Fungsi untuk membuat dataset LSTM
def create_dataset(data, look_back=1):
    """Mengkonversi time series menjadi supervised learning dataset"""
    X, Y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:(i + look_back), 0])
        Y.append(data[i + look_back, 0])
    return np.array(X), np.array(Y)

# Fungsi untuk memuat model
@st.cache_resource
def load_lstm_model():
    """Memuat model LSTM yang sudah terlatih"""
    try:
        model = load_model('lstm_model.h5')
        return model
    except:
        return None

# Header
st.markdown('<div class="main-header">⚡ Prediksi Konsumsi Listrik dengan Model LSTM</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Pengaturan")
st.sidebar.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🔮 Prediksi Test Set", "📈 Prediksi 24 Jam", "ℹ️ Informasi Model"])

# Load data
with st.spinner("Memuat data..."):
    df_hourly, data_scaled, scaler, target_column = load_and_preprocess_data()
    model = load_lstm_model()

if model is None:
    st.error("⚠️ Model LSTM tidak ditemukan! Silakan jalankan notebook terlebih dahulu untuk melatih model.")
    st.stop()

# Tab 1: Data Overview
with tab1:
    st.header("📊 Overview Data Konsumsi Listrik")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(df_hourly):,}")
    with col2:
        st.metric("Period Start", df_hourly.index.min().strftime("%Y-%m-%d"))
    with col3:
        st.metric("Period End", df_hourly.index.max().strftime("%Y-%m-%d"))
    with col4:
        st.metric("Mean Consumption", f"{df_hourly[target_column].mean():.2f} kWh")
    
    st.markdown("---")
    
    # Statistik deskriptif
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📈 Grafik Time Series")
        
        # Pilih range tanggal
        date_range = st.date_input(
            "Pilih Range Tanggal",
            value=(df_hourly.index.min().date(), df_hourly.index.max().date()),
            min_value=df_hourly.index.min().date(),
            max_value=df_hourly.index.max().date()
        )
        
        if len(date_range) == 2:
            start_date, end_date = date_range
            mask = (df_hourly.index.date >= start_date) & (df_hourly.index.date <= end_date)
            df_filtered = df_hourly[mask]
            
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(df_filtered.index, df_filtered[target_column], linewidth=2, color='#1f77b4')
            ax.set_title(f'Konsumsi Listrik dari {start_date} hingga {end_date}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Waktu', fontsize=12)
            ax.set_ylabel('Konsumsi Listrik (kWh)', fontsize=12)
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
    
    with col2:
        st.subheader("📊 Statistik")
        st.dataframe(df_hourly[target_column].describe(), use_container_width=True)
        
        st.markdown("---")
        st.subheader("📋 Sample Data")
        st.dataframe(df_hourly.head(10), use_container_width=True)

# Tab 2: Prediksi Test Set
with tab2:
    st.header("🔮 Evaluasi Model pada Test Set")
    
    LOOK_BACK = 24
    
    # Buat dataset
    X, Y = create_dataset(data_scaled, LOOK_BACK)
    train_size = int(len(X) * 0.8)
    X_test = X[train_size:]
    Y_test = Y[train_size:]
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    # Prediksi
    with st.spinner("Melakukan prediksi..."):
        Y_pred = model.predict(X_test, verbose=0)
        Y_test_actual = scaler.inverse_transform(Y_test.reshape(-1, 1))
        Y_pred_actual = scaler.inverse_transform(Y_pred)
    
    # Metrik
    rmse = np.sqrt(mean_squared_error(Y_test_actual, Y_pred_actual))
    mae = mean_absolute_error(Y_test_actual, Y_pred_actual)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("RMSE (Root Mean Squared Error)", f"{rmse:.2f} kWh", 
                  help="Semakin kecil semakin baik")
    with col2:
        st.metric("MAE (Mean Absolute Error)", f"{mae:.2f} kWh",
                  help="Semakin kecil semakin baik")
    
    st.markdown("---")
    
    # Visualisasi
    test_index = df_hourly.index[LOOK_BACK + train_size:LOOK_BACK + train_size + len(Y_test)]
    
    # Pilih jumlah data yang akan ditampilkan
    display_size = st.slider("Jumlah Data yang Ditampilkan", 100, len(Y_test), min(500, len(Y_test)), 100)
    
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(test_index[:display_size], Y_test_actual[:display_size].flatten(), 
            label='Data Aktual Test Set', linewidth=2, color='#1f77b4', alpha=0.8)
    ax.plot(test_index[:display_size], Y_pred_actual[:display_size].flatten(), 
            label='Prediksi LSTM Test Set', linewidth=2, color='#ff7f0e', alpha=0.8, linestyle='--')
    ax.set_title('Perbandingan Data Aktual vs Prediksi LSTM pada Test Set', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Waktu', fontsize=12)
    ax.set_ylabel('Konsumsi Listrik (kWh)', fontsize=12)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Tabel perbandingan
    if st.checkbox("Tampilkan Tabel Perbandingan"):
        comparison_df = pd.DataFrame({
            'Waktu': test_index[:display_size],
            'Aktual (kWh)': Y_test_actual[:display_size].flatten(),
            'Prediksi (kWh)': Y_pred_actual[:display_size].flatten(),
            'Error (kWh)': (Y_test_actual[:display_size].flatten() - Y_pred_actual[:display_size].flatten())
        })
        comparison_df['Error (%)'] = (comparison_df['Error (kWh)'] / comparison_df['Aktual (kWh)']) * 100
        st.dataframe(comparison_df, use_container_width=True)

# Tab 3: Prediksi 24 Jam
with tab3:
    st.header("📈 Prediksi 24 Jam Ke Depan")
    
    LOOK_BACK = 24
    HOURS_AHEAD = st.sidebar.slider("Jumlah Jam Prediksi", 1, 48, 24, 1)
    
    st.sidebar.markdown("---")
    historical_hours = st.sidebar.slider("Jumlah Jam Histori yang Ditampilkan", 24, 168, 48, 24)
    
    # Simulasi prediksi iteratif
    with st.spinner(f"Memproses prediksi {HOURS_AHEAD} jam ke depan..."):
        # Gunakan 24 jam data aktual terakhir sebagai seed
        last_24_hours = data_scaled[-LOOK_BACK-1:-1].flatten()
        
        iterative_predictions = []
        current_input = last_24_hours.copy()
        
        progress_bar = st.progress(0)
        for i in range(HOURS_AHEAD):
            input_reshaped = current_input.reshape((1, LOOK_BACK, 1))
            next_prediction = model.predict(input_reshaped, verbose=0)[0, 0]
            iterative_predictions.append(next_prediction)
            current_input = np.append(current_input[1:], next_prediction)
            progress_bar.progress((i + 1) / HOURS_AHEAD)
        
        iterative_predictions = np.array(iterative_predictions)
        iterative_predictions_actual = scaler.inverse_transform(iterative_predictions.reshape(-1, 1))
    
    progress_bar.empty()
    
    # Buat index waktu
    last_timestamp = df_hourly.index[-1]
    future_dates = pd.date_range(start=last_timestamp + pd.Timedelta(hours=1), periods=HOURS_AHEAD, freq='H')
    
    # Data historis
    historical_data = df_hourly[-historical_hours:]
    historical_dates = df_hourly.index[-historical_hours:]
    
    # Visualisasi
    fig, ax = plt.subplots(figsize=(16, 7))
    
    # Plot historis
    ax.plot(historical_dates, historical_data[target_column].values, 
            label=f'Data Historis ({historical_hours} Jam Terakhir)', 
            linewidth=2.5, color='#1f77b4', alpha=0.8, marker='o', markersize=4)
    
    # Plot prediksi
    ax.plot(future_dates, iterative_predictions_actual.flatten(), 
            label=f'Prediksi LSTM ({HOURS_AHEAD} Jam Ke Depan)', 
            linewidth=2.5, color='#ff7f0e', alpha=0.9, linestyle='--', marker='s', markersize=5)
    
    # Garis vertikal pemisah
    ax.axvline(x=last_timestamp, color='green', linestyle=':', linewidth=2, 
               label='Pemisah: Histori vs Prediksi', alpha=0.7)
    
    ax.set_title(f'Prediksi Konsumsi Listrik {HOURS_AHEAD} Jam Ke Depan (Prediksi Iteratif)', 
                 fontsize=15, fontweight='bold')
    ax.set_xlabel('Waktu', fontsize=13)
    ax.set_ylabel('Konsumsi Listrik (kWh)', fontsize=13)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Metrik prediksi
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Prediksi Min", f"{iterative_predictions_actual.min():.2f} kWh")
    with col2:
        st.metric("Prediksi Max", f"{iterative_predictions_actual.max():.2f} kWh")
    with col3:
        st.metric("Prediksi Mean", f"{iterative_predictions_actual.mean():.2f} kWh")
    
    st.markdown("---")
    
    # Tabel prediksi
    st.subheader("📋 Detail Prediksi")
    future_df = pd.DataFrame({
        'Waktu': future_dates,
        'Prediksi Konsumsi (kWh)': iterative_predictions_actual.flatten()
    })
    
    st.dataframe(future_df, use_container_width=True)
    
    # Download button
    csv = future_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Prediksi sebagai CSV",
        data=csv,
        file_name=f'prediksi_{HOURS_AHEAD}jam_kedepan.csv',
        mime='text/csv'
    )

# Tab 4: Informasi Model
with tab4:
    st.header("ℹ️ Informasi Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Parameter Model")
        st.write(f"- **Jenis Model**: LSTM (Long Short-Term Memory)")
        st.write(f"- **Architecture**: Sequential")
        st.write(f"- **LSTM Units**: 50")
        st.write(f"- **Dense Units**: 1")
        st.write(f"- **Look Back**: 24 jam")
        st.write(f"- **Optimizer**: Adam")
        st.write(f"- **Loss Function**: Mean Squared Error")
        st.write(f"- **Epochs**: 10")
        st.write(f"- **Batch Size**: 32")
        
        st.markdown("---")
        
        st.subheader("📊 Data Split")
        X, Y = create_dataset(data_scaled, 24)
        train_size = int(len(X) * 0.8)
        st.write(f"- **Train Set**: {train_size} sampel (80%)")
        st.write(f"- **Test Set**: {len(X) - train_size} sampel (20%)")
    
    with col2:
        st.subheader("🔧 Preprocessing")
        st.write("- **Resampling**: 10 menit → 1 jam (mean)")
        st.write("- **Normalisasi**: MinMaxScaler (0-1)")
        st.write("- **Missing Values**: Diisi dengan mean")
        st.write("- **Target Variable**: PowerConsumption_Zone1")
        
        st.markdown("---")
        
        st.subheader("📈 Metrik Evaluasi")
        # Hitung metrik lagi untuk ditampilkan
        X, Y = create_dataset(data_scaled, 24)
        train_size = int(len(X) * 0.8)
        X_test = X[train_size:]
        Y_test = Y[train_size:]
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
        
        Y_pred = model.predict(X_test, verbose=0)
        Y_test_actual = scaler.inverse_transform(Y_test.reshape(-1, 1))
        Y_pred_actual = scaler.inverse_transform(Y_pred)
        
        rmse = np.sqrt(mean_squared_error(Y_test_actual, Y_pred_actual))
        mae = mean_absolute_error(Y_test_actual, Y_pred_actual)
        
        st.metric("RMSE", f"{rmse:.2f} kWh")
        st.metric("MAE", f"{mae:.2f} kWh")
    
    st.markdown("---")
    
    st.subheader("📝 Cara Menggunakan")
    st.write("""
    1. **Data Overview**: Lihat statistik dan visualisasi data konsumsi listrik
    2. **Prediksi Test Set**: Evaluasi performa model pada data uji
    3. **Prediksi 24 Jam**: Dapatkan prediksi konsumsi listrik untuk jam-jam ke depan
    4. **Informasi Model**: Lihat detail tentang model dan preprocessing yang digunakan
    """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 1rem;'>
        Made with ⚡ using Streamlit | LSTM Model for Power Consumption Prediction
    </div>
    """,
    unsafe_allow_html=True
)

