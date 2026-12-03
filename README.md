# HornSense
Sistem Peringatan Bunyi Klakson pada Perangkat Embedded dengan Modalitas Suara.

## Jalankan di Windows
1. Ekstrak ZIP dan buka folder ini di VS Code.
2. Gunakan Python 3.11. Buka terminal di folder ini.
3. Jalankan `python -m pip install -r requirements.txt`.
4. Jalankan `python -m streamlit run app.py` (atau buka `run_windows.bat` setelah instalasi).

## Cara menggunakan
Navigasi berada di bagian atas halaman, bukan sidebar. Gunakan sakelar Dark mode di kanan navigasi. Nonaktif = Light mode, aktif = Dark mode.
- **Deteksi Audio:** unggah WAV (8–192 kHz, maksimum 120 detik); dengarkan audio, lihat waveform, FFT, spektrogram, MFCC, dan prediksi segmen. Atur threshold. Setelah model siap, klik Simpan hasil pengujian. Label aktual opsional.
- **Latih Model:** unduh [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html), ekstrak, masukkan path folder UrbanSound8K, lalu klik Mulai pelatihan. Folder harus berisi `audio/fold1` hingga `audio/fold10` dan `metadata/UrbanSound8K.csv`. Model dan evaluasi disimpan otomatis di sebelah app.py (`model.json`, `evaluasi.csv`). Unduh model dan evaluasi dari menu Latih Model. Data asli tidak disertakan dalam ZIP ini.
- **Evaluasi:** lihat confusion matrix dan metrik 10-fold resmi pada level klip; unduh CSV. Threshold 0,50 adalah default; nilai lain bersifat eksploratif.
- **Histori & Laporan:** unduh hasil sesi aktif serta paket ZIP yang berisi data yang tersedia. Histori tidak bertahan setelah sesi browser berakhir.

## Training tanpa membuka dashboard
Setelah instalasi library, jalankan `python train_model.py "C:/path/UrbanSound8K"` dari folder proyek. Unggah `model.json` dan `evaluasi.csv` yang dihasilkan pada menu Latih Model.

## Deploy Streamlit Community Cloud
Latih model di komputer lokal. Upload semua kode, termasuk `.streamlit/config.toml`, ke repository GitHub. Unggah `model.json` dan opsional `evaluasi.csv` melalui menu Latih Model. Model unggahan berlaku selama sesi browser. Jika ingin model siap secara otomatis bagi semua pengunjung, simpan `model.json` dan `evaluasi.csv` di repository. Dataset mentah tidak perlu diunggah. Pilih `app.py` sebagai main file pada Streamlit Community Cloud. Path folder laptop tidak bisa dibaca server cloud. File joblib lama dapat dikonversi secara lokal dengan `python convert_model.py model.joblib model.json` (hanya untuk model tepercaya). JSON mengandung parameter scaler dan Logistic Regression, bukan objek Python yang dapat dieksekusi.

## Metode
Mono 16 kHz; jendela 1 detik, overlap 50%; 13 MFCC (mean dan standar deviasi, 26 fitur); StandardScaler + Logistic Regression dengan class_weight balanced. Target `car_horn` (ID 1); pembanding: air_conditioner, dog_bark, engine_idling, jackhammer, siren, street_music. Evaluasi out-of-fold memakai 10 fold resmi, maksimum skor segmen per klip. Model akhir dilatih pada seluruh subset. Rekaman sendiri dapat digunakan untuk pengujian eksternal; tidak diperlukan untuk ketersediaan kelas klakson.

Label klip diwariskan ke segmen dan tidak merupakan anotasi kejadian presisi. Skor bukan probabilitas terkalibrasi. Ini prototipe indikatif berbasis web, bukan firmware embedded atau sertifikasi keselamatan.
