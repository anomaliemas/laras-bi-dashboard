# LARAS - Analitik Booking & Kualitas Udara

**LARAS** = **Layanan Analitik Reservasi dan Atmosfer — Studi Delhi NCR 2024**.

Dashboard Streamlit untuk eksplorasi deskriptif 10.000 booking perjalanan dan pengukuran PM2.5 dari stasiun CPCB ITO Delhi pada 2024. Proyek studi kasus akademik independen; **bukan layanan Uber resmi** dan bukan pemantauan kualitas udara real-time.

## Sumber data online

Folder `data/` berasal dari ekspor **agregat PostgreSQL Data Warehouse** `uas_bi_ncr` pada **3 Desember 2026**, bukan `booking_air_joined.csv` pratinjau lama. Berisi:

- `booking_daily.csv`: 366 tanggal, total 10.000 booking, 6.200 selesai.
- `booking_reasons_daily.csv`: agregat alasan/status tidak selesai berdasarkan tanggal.
- `booking_vehicles_daily.csv`: agregat kendaraan berdasarkan tanggal.
- `pm25_daily.csv`: 366 tanggal (364 nilai PM2.5 valid), agregat pengukuran ITO Delhi.
- `manifest.json`: metadata ekspor dan hitungan baris.

**Mode online:** indikator **SNAPSHOT DW 2024** menunjukkan pembacaan file agregat historis, **bukan koneksi PostgreSQL live**. Jika PostgreSQL yang valid disediakan dalam `st.secrets`, aplikasi lebih dahulu memakainya dan menampilkan **DATA WAREHOUSE AKTIF**.

Perbandingan PM2.5 dengan booking bersifat deskriptif; tidak membuktikan sebab-akibat. Visual kategori harian bukan AQI resmi. Data booking merupakan sampel publik, dan pengukuran udara hanya mencakup satu stasiun.

## Deploy Streamlit Community Cloud

1. Buat repository GitHub publik, contoh `laras-bi-dashboard`.
2. Unggah **isi folder paket ini** ke **root repository**: `app.py`, `requirements.txt`, `assets/`, `data/`, `.streamlit/config.toml`, `README.md`, `.gitignore`.
3. **Jangan unggah** `.streamlit/secrets.toml`, password PostgreSQL, folder ekspor pribadi, atau `booking_air_joined.csv` lama.
4. Buka https://share.streamlit.io/ → **Create app / New app** → pilih repository, branch `main`, main file `app.py` → Deploy.
5. Sesudah terbuka, pastikan status atas adalah **SNAPSHOT DW 2024**, lalu uji filter **1 Jan–31 Mar 2024** (booking 2.499, selesai 1.551, PM2.5 124,38 µg/m³ rata-rata dari 91 hari valid).

Tidak dibutuhkan Docker atau database online untuk mode snapshot. Jangan tambahkan secrets ke Streamlit Cloud apabila tidak diperlukan.

## Jalankan lokal

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika file `.streamlit/secrets.toml` yang valid tersedia secara lokal, aplikasi akan mencoba PostgreSQL. Bila tidak, sumbernya beralih ke snapshot Data Warehouse dari `data/`.

## Ruang lingkup

Empat halaman: Beranda, Overview Booking, Analisis Kualitas Udara, Tentang Data & Metodologi. Visualisasi dan logika KPI mengikuti sumber yang tersedia. Label sumber ditampilkan transparan.

## Keamanan dan integritas

Paket hanya memuat kode, aset statis, dan agregat data historis. Tidak memuat kredensial, individual booking records, atau `secrets.toml`. Penggunaan dalam evaluasi UEQ-S sebaiknya setelah responden mencoba tugas-tugas yang sama pada versi dashboard yang identik.
