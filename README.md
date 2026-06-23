# SolarGuard AI Premium Streamlit App

SolarGuard AI adalah aplikasi Streamlit untuk klasifikasi kondisi panel surya menggunakan model YOLOv8 Classification dalam format ONNX.

## Fitur

Aplikasi ini sudah dibuat ulang dari awal dengan UI/UX yang lebih rapi dan profesional.

Fitur utama:

- Upload satu atau banyak gambar panel surya
- Prediksi kelas kondisi panel
- Confidence score
- Confidence gauge
- Model accuracy gauge
- Overall accuracy 90.23%
- Top-1 accuracy 90.20%
- Top-5 accuracy 99.20%
- Per-class performance
- Probability chart
- Rekomendasi tindakan otomatis
- Riwayat prediksi
- Download probability CSV
- Download HTML report
- Download model performance CSV
- Sidebar navigasi

## Class Label

Model mendeteksi 6 kelas:

- Bird-drop
- Clean
- Dusty
- Electrical-damage
- Physical-Damage
- Snow-Covered

## Model Performance

Angka berikut diambil dari notebook pelatihan dan evaluasi model:

| Metric | Value |
|---|---:|
| Overall Accuracy | 90.23% |
| Top-1 Accuracy | 90.20% |
| Top-5 Accuracy | 99.20% |
| Training Images | 619 |
| Validation Images | 133 |
| Test Images | 133 |

## Cara Menjalankan

Masuk ke folder project:

```bash
cd solarguard_ai_premium
```

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan virtual environment di Windows:

```bash
.venv\Scripts\activate
```

Install library:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

## Jika Library Belum Terinstall

Jalankan:

```bash
pip install streamlit onnxruntime numpy pillow pandas plotly
```

## Struktur Folder

```text
solarguard_ai_premium/
├── app.py
├── requirements.txt
├── run_app.bat
├── README.md
├── model/
│   └── best.onnx
└── .streamlit/
    └── config.toml
```

## Catatan

Aplikasi ini adalah sistem klasifikasi gambar, bukan object detection. Hasilnya berupa kelas kondisi panel, bukan bounding box lokasi kerusakan.
