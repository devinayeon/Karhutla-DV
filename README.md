# Karhutla-DV

Visualisasi data titik panas kebakaran hutan dan lahan (karhutla) Indonesia 2019–2025, ditambah model prakiraan titik panas satu minggu ke depan per grid NASA POWER.

| Folder | Isi |
|---|---|
| `src/karhutla-hotspot.ipynb` | Notebook analisis, 18 grafik, dan pelatihan model |
| `src/karhutla_model/` | Paket inferensi model |
| `models/` | Artefak model (`xgb_titik_panas.json`) dan kartu model (`model_card.json`) |
| `tests/` | Uji kesiapan inferensi |
| `data/raw`, `data/processed` | Data masukan dan tabel ringkas untuk dasbor |
| `docs/figures/` | Grafik hasil notebook |

## Inferensi model

Model XGBoost (objektif Tweedie, 93 pohon) memprakirakan jumlah deteksi titik panas SiPongi pada minggu berikutnya untuk setiap grid NASA POWER. Kinerja pada data uji 2025: MAE 2,33; RMSE 12,58; R² 0,24 (acuan persistensi: 2,66; 15,96; −0,23).

Semua perintah dijalankan dari folder `Final Version`. Pasang dependensi:

```
py -3.12 -m pip install -r requirements-inferensi.txt
```

### 1. Dari data harian (prakiraan minggu depan)

Masukan:
- CSV cuaca harian NASA POWER per grid, dengan kolom `POWER_Grid_ID`, `POWER_Grid_Latitude`, `POWER_Grid_Longitude`, `NASA_Date_UTC`, `T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `PRECTOTCORR`, `WS10M`, `ALLSKY_SFC_SW_DWN`.
- CSV deteksi SiPongi, dengan kolom `POWER_Grid_ID` dan `NASA_Date_UTC` (satu baris per deteksi).

Minimal lima minggu data harian berturut-turut. Model memprakirakan minggu setelah minggu fitur lengkap terakhir.

```
py -3.12 -m src.karhutla_model.prediksi --cuaca-harian nasa_harian.csv --deteksi sipongi.csv --keluaran prakiraan.csv
```

Tambahkan `--minggu-fitur 2025-09-15` (hari Senin) untuk memilih minggu fitur tertentu. Contoh hasil untuk minggu 29 Desember 2025 ada di `data/processed/prakiraan_grid_minggu_2025-12-29.csv`.

### 2. Dari tabel fitur yang sudah jadi

Tabel berisi 18 kolom fitur seperti `data/raw/ml_dataset_grid_weekly_final.csv`. Kolom `POWER_Grid_ID`, `week_start`, dan `target_week_start` opsional, tetapi disarankan agar keluaran dapat diurutkan per minggu dan diperiksa.

```
py -3.12 -m src.karhutla_model.prediksi --fitur fitur.csv --keluaran prediksi.csv
```

### 3. Dari Python

```python
from src.karhutla_model import ModelTitikPanas, bangun_fitur_mingguan

model = ModelTitikPanas.muat()
fitur = bangun_fitur_mingguan(cuaca_harian_df, deteksi_df)
hasil = model.prediksi_tabel(fitur[fitur["week_start"] == fitur["week_start"].max()])
```

### 4. Dari Streamlit

`app_streamlit.py` adalah contoh aplikasi Streamlit yang memakai model ini. Jalankan dari folder root proyek:

```
pip install -r requirements.txt
streamlit run app_streamlit.py
```

Pilih sumber data di kartu **Data Masukan**:
- **Contoh**: minggu fitur 15 September 2025 (`data/sample/fitur_contoh_2025-09-15.csv`). Berkas ini juga memuat nilai aktual sebagai pembanding.
- **CSV fitur mingguan**: tabel dengan 18 kolom fitur, sama seperti mode 2.
- **Data harian NASA POWER + SiPongi**: dua CSV, sama seperti mode 1. Batas unggah bawaan Streamlit 200 MB per berkas, jadi potong data harian ke beberapa minggu terakhir.

Halaman menampilkan:
- total prakiraan, total aktual (bila ada), jumlah grid kering, dan jumlah grid dengan data tidak lengkap
- tabel grid prioritas
- peta D3 lokasi grid prioritas; ukuran dan warna lingkaran mengikuti prakiraan
- tombol unduh CSV

Gaya tampilan (latar krem, kartu ber-border gelap, pil KPI, grafik D3) mengikuti dasbor tim di `style-works/visualization.py`, jadi kedua halaman terlihat satu keluarga.
`.streamlit/config.toml` mengunci tema terang dengan warna yang sama. Tanpa berkas ini, browser atau OS dalam mode gelap membuat teks widget berwarna terang di atas kartu krem sehingga tidak terbaca. Berkas ini dibaca saat `streamlit run` dijalankan dari folder root proyek.

Input yang ditolak model muncul sebagai pesan galat, bukan traceback. Peringatan `PeringatanInput` muncul di halaman.

Untuk memasang model di aplikasi Streamlit lain, salin folder `src/karhutla_model/` dan `models/`, lalu:

```python
import streamlit as st
from src.karhutla_model import ModelTitikPanas

@st.cache_resource          # model dimuat sekali per proses, bukan setiap interaksi
def muat_model():
    return ModelTitikPanas.muat()

hasil = muat_model().prediksi_tabel(fitur_df)
st.dataframe(hasil.sort_values("peringkat_prioritas"))
```

Streamlit Community Cloud membaca `requirements.txt` di root repo. Artefak `models/` sudah ada di repo, jadi aplikasi tidak perlu melatih ulang saat deploy.

### Kolom keluaran

| Kolom | Arti |
|---|---|
| `prediksi_titik_panas` | Jumlah deteksi yang diharapkan pada minggu target (≥ 0) |
| `peringkat_prioritas` | 1 = grid dengan prakiraan tertinggi pada minggu target yang sama |
| `hujan_4mgg_mm`, `grid_waspada_hujan` | Curah hujan empat minggu dan aturan waspada ≤ 50 mm (laporan subbab 6.4) |
| `data_tidak_lengkap` | Jendela data menyentuh periode tanpa deteksi nasional ≥ 14 hari; prediksi tidak dapat diandalkan |

Gunakan `peringkat_prioritas` untuk menentukan grid yang dipantau lebih dulu. Model meremehkan lonjakan mendadak: pada 22 September 2025 prediksinya 3.677 deteksi, sedangkan aktualnya 13.762. Jangan umumkan angka prediksi sebagai jumlah pasti.

### Validasi input

Model menolak input yang:
- tidak punya salah satu kolom fitur
- berisi nilai kosong atau teks
- berisi hitungan negatif atau pecahan
- punya `target_week_sin`/`target_week_cos` yang tidak sesuai `target_week_start`

Model memberi peringatan bila nilai fitur di luar rentang data latih atau grid tidak ada di data latih. Artefak ditolak bila checksum-nya tidak cocok dengan kartu model.

### Melatih ulang dan menguji

`latih.py` menjalankan aturan pengeluaran periode kosong dan pelatihan yang sama dengan notebook (sel 16 dan 49), lalu menulis ulang `models/`.

```
py -3.12 -m src.karhutla_model.latih
py -3.12 -m unittest discover -s tests -t . -v
```

Uji paritas memastikan:
- prediksi artefak sama dengan ekspor notebook (`prediksi_grid_mingguan_2025.csv`)
- metrik sama dengan laporan
- fitur yang dibangun dari data harian identik dengan `ml_dataset_grid_weekly_final.csv`

Uji yang membutuhkan berkas data besar dilewati bila berkasnya tidak ada.
