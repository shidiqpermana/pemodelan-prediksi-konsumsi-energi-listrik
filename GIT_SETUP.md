# Panduan Setup Git dan Push ke GitHub

## 1. Inisialisasi Git Repository

```bash
git init
```

## 2. Tambahkan Remote Repository

```bash
git remote add origin https://github.com/shidiqpermana/pemodelan-prediksi-konsumsi-energi-listrik.git
```

## 3. Tambahkan File ke Staging

```bash
git add .
```

## 4. Commit Perubahan

```bash
git commit -m "Initial commit: LSTM model untuk prediksi konsumsi listrik"
```

## 5. Push ke GitHub

```bash
git branch -M main
git push -u origin main
```

## Catatan Penting

File yang akan diabaikan oleh Git (sesuai `.gitignore`):
- ✅ Model terlatih (`*.h5`, `*.pkl`)
- ✅ File output prediksi (`prediksi_*.csv`)
- ✅ Cache Python (`__pycache__/`, `*.pyc`)
- ✅ Virtual environment (`venv/`, `env/`)
- ✅ Jupyter Notebook checkpoints
- ✅ IDE files (`.vscode/`, `.idea/`)
- ✅ Streamlit cache (`.streamlit/`)

File yang akan di-commit:
- ✅ `power_consumption_lstm_analysis.ipynb` (Notebook)
- ✅ `streamlit_app.py` (Aplikasi Streamlit)
- ✅ `requirements.txt` (Dependencies)
- ✅ `powerconsumption.csv` (Data input)
- ✅ `.gitignore` (File ini)
- ✅ `README.md` (Dokumentasi)

**Peringatan**: File `powerconsumption.csv` akan di-commit. Jika file ini terlalu besar (>100MB), pertimbangkan untuk:
1. Menghapusnya dari commit dengan menambahkan `*.csv` ke `.gitignore`
2. Menggunakan Git LFS (Large File Storage)
3. Menyimpan data di tempat lain dan menambahkan instruksi di README

