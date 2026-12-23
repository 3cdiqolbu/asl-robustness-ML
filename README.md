# ASL Static Robustness Lab

Aplikasi web interaktif berbasis **Streamlit** untuk mengevaluasi dan membandingkan ketahanan empat konfigurasi fitur (**HOG**, **LBP**, fusi **HOG+LBP**, dan **HOG+LBP+PCA**) pada **Linear SVM** (`LinearSVC`) dalam klasifikasi 24 alfabet statis *American Sign Language* (A–Y, tanpa J & Z).

[![Code Ocean DOI](https://img.shields.io/badge/Code%20Ocean-10.24433%2FCO.7997775.v1-0F766E)](https://doi.org/10.24433/CO.7997775.v1)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-FF4B4B)](https://streamlit.io/)

---

## Ringkasan Proyek

Proyek ini menggunakan dataset **Sign Language MNIST** (`27.455` citra latih dan `7.172` citra uji, ukuran `28×28` *grayscale*). Seluruh model dilatih pada citra bersih dengan pencegahan *data leakage* (`StandardScaler` dan `PCA` hanya di-*fit* pada data latih), kemudian diuji ketahanannya pada **5 kondisi kualitas gambar**:

1. **Normal** — Citra asli tanpa gangguan.
2. **Gaussian Blur** — $\sigma = 1.0$.
3. **Redup** — Faktor kecerahan $\times 0.65$.
4. **Terang** — Faktor kecerahan $\times 1.25$ (dengan *clipping* `[0, 1]`).
5. **Gaussian Noise** — $\sigma = 0.06$ (`SEED = 42`).

### Empat Skenario Model (`LinearSVC`)

| Skenario | Deskriptor Fitur | Dimensi Fitur | Nilai $C$ | Ukuran Model | Keterangan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **S1** | HOG | 1.296 | 10.0 | ~262,4 KB | Kontur & arah gradien |
| **S2** | LBP (grid $4\times 4$) | 160 | 1.0 | ~33,5 KB | Tekstur lokal *uniform* ($P=8, R=1$) |
| **S3** | HOG + LBP | 1.456 | 0.1 | ~294,7 KB | **Model Terbaik** (fusi bentuk + tekstur) |
| **S4** | HOG + LBP + PCA (95%) | 433 | 0.1 | ~2.410,1 KB | Reduksi dimensi 70,3%, namun file ~8× lebih besar |

### Hasil Evaluasi (Macro F1 %, 7.172 Citra Uji)

| Skenario | Normal | Blur | Redup | Terang | Noise |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S1 (HOG)** | 88,18 | 78,60 | 86,82 | 81,80 | **35,15** |
| **S2 (LBP)** | 65,21 | 29,25 | 61,78 | 51,52 | 2,12 |
| **S3 (HOG+LBP)** | **89,73** | **81,92** | **88,99** | **83,94** | 32,55 |
| **S4 (HOG+LBP+PCA)** | 87,95 | 76,78 | 87,74 | 82,75 | 33,65 |

> Pada kondisi normal, **S3 (HOG+LBP)** mencapai akurasi **90,17%** dan *Macro F1* **89,73%**. Seluruh model mengalami penurunan tajam pada *Gaussian noise*, menunjukkan perlunya *denoising* atau *noise-augmented training* untuk implementasi dunia nyata.

---

## Pembaruan UI/UX (Versi Terbaru)

- **Tema Terang Kustom (`.streamlit/config.toml`):** Palet *slate* & *teal* (`#0F766E`), sudut membulat (`baseRadius = "large"`), garis batas halus (`#E2E8F0`), serta `toolbarMode = "minimal"` agar menyatu dengan gambar *Confusion Matrix* berlatar putih.
- **Tata Letak & Navigasi Modern (`app.py`):**
  - *Hero Banner* bergradien dengan *pill tags* metadata proyek.
  - Pemilihan model di Sidebar menggunakan `st.pills` (*multi-select*).
  - **Tab 1 — Lab Uji & Simulasi Gangguan:** Kontrol ringkas memakai `st.segmented_control` + `st.popover("Atur intensitas")`, *grid* visualisasi `2×2` (Asli, Kondisi Uji, Peta HOG, Peta LBP), kartu prediksi fokus, tabel komparasi S1–S4 dengan pewarnaan status (`✓ Benar` / `✗ Salah`), serta grafik batang *Top-3 Decision Margin*.
  - **Tab 2 — Evaluasi & Ketahanan (S1–S4):** 4 kartu KPI, grafik interaktif Plotly (*Macro F1* & *Trade-off* ukuran file vs performa), tabel penurunan ΔF1 dengan *heatmap* `background_gradient`, serta inspeksi *Confusion Matrix* dan laporan per huruf dengan `ProgressColumn`.
  - **Tab 3 — Metodologi & Reproduksibilitas:** Alur eksperimen 4 kartu sejajar, tautan langsung ke Code Ocean (DOI) dan GitHub, batasan domain, serta tabel ringkasan artefak model.
  - Seluruh komponen telah diperbarui ke `width="stretch"` dan mendukung tampilan responsif (*mobile-friendly*).

---

## Struktur Repositori

```text
asl-robustness-ML/
├── .streamlit/
│   └── config.toml                      # Tema terang slate-teal & toolbar minimal
├── artifacts/
│   ├── class_labels.json                # Pemetaan 24 kelas huruf ASL (A–Y tanpa J & Z)
│   ├── sample_asl.csv                   # 24 sampel uji resmi (1 per huruf)
│   ├── model_S1_hog_svm.joblib
│   ├── model_S2_lbp_svm.joblib
│   ├── model_S3_hog_lbp_svm.joblib
│   └── model_S4_hog_lbp_pca_svm.joblib
├── results/
│   ├── evaluation_metrics.csv
│   ├── evaluation_metrics.txt
│   ├── classification_report_S*_normal.csv
│   ├── confusion_matrix_S*_normal.png
│   └── macro_f1_comparison.png
├── american_sign_language.png           # Referensi visual 24 gestur alfabet ASL
├── app.py                               # Aplikasi utama Streamlit
├── requirements.txt                     # Daftar dependensi (scikit-learn>=1.9.0, numpy>=2.0)
├── .gitignore
└── README.md
```

---

## Cara Menjalankan di Lokal

1. **Clone repositori:**
   ```bash
   git clone https://github.com/3cdiqolbu/asl-robustness-ML.git
   cd asl-robustness-ML
   ```

2. **Instal dependensi (disarankan Python 3.11):**
   ```bash
   pip install -r requirements.txt
   ```
   > Model `.joblib` diserialisasi menggunakan `scikit-learn>=1.9.0` dan `numpy>=2.0`. Pastikan versi pustaka sesuai agar `joblib.load()` berjalan tanpa galat.

3. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```
   *(Di Windows jika perintah `streamlit` belum ada di `PATH`, gunakan `python -m streamlit run app.py`.)*

---

## Reproduksibilitas & Tautan

- **Repositori GitHub:** [https://github.com/3cdiqolbu/asl-robustness-ML](https://github.com/3cdiqolbu/asl-robustness-ML)
- **Code Ocean Compute Capsule (ID `7997775`):** [https://doi.org/10.24433/CO.7997775.v1](https://doi.org/10.24433/CO.7997775.v1)

---

## Tim Peneliti

Program Studi Informatika — Universitas Muhammadiyah Malang (UMM)

- **Tricahyo Diqolbu**
- **M. Rayhan Shaffarukhan Alkamaly**
- **Reva Trisdianto**
- **Dosen Pembimbing:** Agus Eko Minarno