# Deteksi Ekspresi Wajah (Facial Expression Recognition)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

**Proyek Kelompok UTS & UAS — Pengantar Algoritma Deep Learning**  
**Dataset:** FER-2013 | **Model final:** ResNet18 Fine-tuning | **Aplikasi:** Versi 2

## Unduh Model Terlatih

Bobot model ResNet18 Fine-tuning tersedia pada halaman [GitHub Releases](../../releases/latest).

1. Unduh file `best_model.pt`.
2. Buat folder `models/` pada direktori utama proyek jika belum tersedia.
3. Masukkan file `best_model.pt` ke folder `models/`.
4. Jalankan aplikasi sesuai panduan instalasi.

Pengguna tidak perlu melakukan pelatihan ulang model.

Paket proyek lengkap juga tersedia pada halaman GitHub Releases.

## 1. Deskripsi proyek

Deteksi Ekspresi Wajah merupakan aplikasi berbasis web yang mengimplementasikan deep learning untuk mengklasifikasikan ekspresi visual wajah ke dalam tujuh kelas. Pengguna dapat menggunakan webcam secara langsung atau mengunggah gambar. Sistem mendeteksi lokasi wajah, melakukan preprocessing, dan menghasilkan prediksi kelas beserta skor confidence, distribusi skor softmax, serta visualisasi Grad-CAM jika diaktifkan.

Proyek dikembangkan dalam dua tahap yang saling berkesinambungan. Tahap UTS membangun fondasi dataset serta baseline MLP dan CNN sederhana. Tahap UAS mengembangkan Advanced CNN, menerapkan transfer learning menggunakan ResNet18, melakukan hyperparameter tuning, studi ablasi, analisis bias antarkelas, analisis robustness, dan mengintegrasikan model terbaik ke aplikasi.

Aplikasi ditujukan untuk pembelajaran dan demonstrasi akademik. Sistem mengklasifikasikan ekspresi visual, bukan mengetahui emosi internal atau kondisi psikologis seseorang.

## 2. Anggota kelompok

| No. | Nama | NIM |
| --- | --- | --- |
| 1 | Tulus Andriansah | 2330105030002 |
| 2 | Meisya Pradana Mentari | 2330105030020 |
| 3 | Alvin Nugraha Tangkawata | 2330305030085 |
| 4 | Arbiyannoor Ilham Sanusie | 223020503097 |
| 5 | Christian Iuliano | 203010503003 |

## 3. Tujuan proyek

1. Membangun sistem klasifikasi tujuh ekspresi wajah menggunakan dataset FER-2013.
2. Mengembangkan model CNN lanjutan dan menerapkan transfer learning untuk meningkatkan performa dibandingkan baseline UTS.
3. Mengevaluasi model menggunakan accuracy, macro F1-score, weighted F1-score, confusion matrix, dan metrik per kelas.
4. Menganalisis pengaruh hyperparameter dan komponen model melalui tuning dan studi ablasi, serta meninjau bias kelas dan sensitivitas terhadap transformasi citra.
5. Mengimplementasikan model terpilih dalam aplikasi berbasis web yang mendukung webcam, unggahan gambar, dan interpretabilitas Grad-CAM.
6. Mendemonstrasikan penggunaan deep learning dengan memperhatikan keterbatasan, privasi, serta risiko penyalahgunaan model.

## 4. Fitur aplikasi

| Fitur | Deskripsi |
| --- | --- |
| Webcam | Menampilkan video langsung dengan pembaruan prediksi secara berkala. |
| Unggah gambar | Menganalisis foto utuh maupun citra wajah yang telah dipotong. |
| Deteksi wajah | Mendeteksi lokasi wajah menggunakan Haar Cascade OpenCV, termasuk beberapa wajah dalam satu frame. |
| Klasifikasi ekspresi | Menampilkan label, bounding box, dan confidence score. |
| Probabilitas ekspresi | Menampilkan distribusi skor softmax untuk tujuh kelas. |
| Minimum confidence | Menandai prediksi di bawah ambang yang dipilih sebagai tidak meyakinkan. |
| Resolusi analisis | Menyesuaikan beban pemrosesan webcam melalui pilihan 320, 480, atau 640 piksel. |
| Grad-CAM | Memvisualisasikan area wajah terbesar yang berkontribusi terhadap prediksi. |
| Indikator performa | Menampilkan waktu respons dan laju pembaruan hasil inferensi webcam. |

### Kelas ekspresi

| Label model | Keterangan |
| --- | --- |
| `angry` | Marah |
| `disgust` | Jijik |
| `fear` | Takut |
| `happy` | Senang |
| `neutral` | Netral |
| `sad` | Sedih |
| `surprise` | Terkejut |

## 5. Teknologi yang digunakan

| Teknologi | Kegunaan |
| --- | --- |
| Python | Bahasa pemrograman utama |
| PyTorch dan Torchvision | Pengembangan model, preprocessing, dan inferensi |
| OpenCV | Deteksi dan pengolahan citra wajah |
| Flask | Server web lokal dan endpoint prediksi |
| HTML, CSS, JavaScript | Antarmuka aplikasi dan akses webcam melalui browser |
| NumPy, Pandas, Pillow | Pengolahan data dan gambar |
| Scikit-learn, SciPy, Matplotlib | Evaluasi, analisis statistik, dan visualisasi |
| Google Colab | Pelatihan dan eksperimen model menggunakan GPU |

## 6. Dataset dan hasil eksperimen

Dataset [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) berisi citra wajah grayscale berukuran 48 × 48 piksel. Setelah pembersihan pada tahap UTS, sebanyak 34.090 citra digunakan dengan pembagian yang dipertahankan pada UAS.

| Subset | Jumlah citra |
| --- | ---: |
| Training | 24.220 |
| Validation | 2.692 |
| Testing | 7.178 |
| **Total** | **34.090** |

### Perbandingan performa model

| Model | Accuracy | Macro F1-score | Weighted F1-score |
| --- | ---: | ---: | ---: |
| MLP (UTS) | 42,07% | 37,40% | 41,31% |
| CNN sederhana (UTS) | 55,29% | 52,11% | 55,29% |
| Advanced CNN (UAS) | 61,09% | 56,04% | 60,42% |
| ResNet18 Feature Extraction (UAS) | 44,55% | 35,52% | 42,01% |
| **ResNet18 Fine-tuning (UAS)** | **67,05%** | **64,83%** | **66,90%** |

ResNet18 Fine-tuning dipilih berdasarkan macro F1-score validation sebesar 63,20%. Dibandingkan CNN sederhana UTS, model final meningkatkan accuracy testing sebesar 11,76 poin persentase dan macro F1-score sebesar 12,72 poin persentase.

| Spesifikasi model final | Nilai |
| --- | --- |
| Arsitektur | ResNet18, pretrained ImageNet, fine-tuning seluruh parameter |
| Input model | 3 × 112 × 112 (grayscale dikonversi menjadi tiga kanal) |
| Jumlah parameter | 11.180.103 |
| Epoch terbaik | 15 |
| Optimizer | AdamW |
| Learning rate awal | 0,0001 |
| Bobot terlatih | `models/best_model.pt` |

Angka di atas merupakan hasil evaluasi dataset testing FER-2013, bukan jaminan performa pada webcam. Hasil lengkap tersedia di [`reports/uas/`](reports/uas/) dan [`MODEL_CARD.md`](MODEL_CARD.md).

## 7. Alur kerja sistem


flowchart TD
    A[Webcam atau unggah gambar] --> B{Citra sudah di-crop?}
    B -->|Tidak| C[Deteksi wajah OpenCV]
    C --> D[Face cropping]
    B -->|Ya, khusus unggahan| E[Preprocessing]
    D --> E
    E --> F[Inferensi ResNet18]
    F --> G[Softmax dan minimum confidence]
    G --> H[Label, confidence, dan bounding box]
    F --> I[Grad-CAM opsional]


Pada mode webcam, video asli ditampilkan langsung oleh browser. Frame analisis dikirim secara berkala ke server Flask sehingga proses inferensi tidak harus menahan tampilan video. Overlay prediksi mengikuti hasil inferensi terbaru dan dapat sedikit tertinggal saat wajah bergerak cepat.

## 8. Instalasi dan menjalankan aplikasi

### Prasyarat

- Python 64-bit (Python 3.11 atau 3.12 direkomendasikan).
- Visual Studio Code atau terminal.
- Browser Chrome atau Edge serta webcam jika ingin menggunakan mode kamera.
- Koneksi internet untuk instalasi dependensi; GPU dan dataset mentah tidak diperlukan untuk menjalankan aplikasi dengan checkpoint yang tersedia.

### Langkah 1 — Persiapkan proyek

Ekstrak `DeteksiEkspresiWajah_FINAL.zip`, lalu buka folder `DeteksiEkspresiWajah_FINAL` di VS Code melalui **File → Open Folder**. Buka **Terminal → New Terminal** dan gunakan PowerShell.

Pastikan terminal berada di folder yang langsung berisi `app.py`, `requirements.txt`, dan folder `models/`. Periksa versi Python:

```powershell
python --version
py -0p
```

### Langkah 2 — Buat virtual environment

```powershell
py -3.11 -m venv .venv
```

Jika menggunakan Python 3.12, ganti `-3.11` menjadi `-3.12`. Jika Python yang sesuai sudah terdaftar di PATH, gunakan `python -m venv .venv` sebagai alternatif. Jalankan hanya salah satu perintah.

### Langkah 3 — Instal library

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Tidak perlu mengaktifkan virtual environment secara manual karena perintah di atas langsung menggunakan interpreter di dalam `.venv`.

### Langkah 4 — Periksa checkpoint model

```powershell
Test-Path .\models\best_model.pt
```

Hasil yang diharapkan adalah `True`. Checkpoint sudah tersedia pada paket final. Jika tidak ada, salin checkpoint asli hasil Colab ke `models/`. Aplikasi akan menggunakan CNN baseline UTS sebagai fallback apabila `best_model.pt` tidak ditemukan, sehingga keberadaan checkpoint perlu dipastikan sebelum demo.

### Langkah 5 — Jalankan aplikasi

```powershell
.\.venv\Scripts\python.exe app.py
```

Buka **[http://127.0.0.1:5000](http://127.0.0.1:5000)** melalui browser. Pastikan header menampilkan `Model: resnet18 · Checkpoint terpilih`.

Biarkan terminal berjalan selama aplikasi digunakan. Tekan `Ctrl+C` untuk menghentikan server.

Untuk penggunaan berikutnya, cukup buka folder proyek dan jalankan perintah `app.py` di atas. Instalasi hanya perlu dilakukan sekali selama virtual environment masih tersedia.

> Linux/macOS: gunakan `python3 -m venv .venv`, lalu ganti semua pemanggilan `.\.venv\Scripts\python.exe` dengan `.venv/bin/python`. Instalasi lintas platform belum diuji secara langsung pada proyek ini.

## 9. Cara penggunaan

### Mode webcam

1. Pilih tab **Webcam**.
2. Pilih resolusi analisis (480 px direkomendasikan sebagai pengaturan awal).
3. Klik **Mulai webcam**, lalu izinkan akses kamera pada browser.
4. Arahkan wajah ke kamera. Perhatikan bounding box, label ekspresi, confidence, dan distribusi skor setiap kelas.
5. Aktifkan Grad-CAM jika ingin melihat visualisasi kontribusi area wajah terhadap prediksi.
6. Klik **Stop webcam** setelah selesai.

### Mode unggah gambar

1. Pilih tab **Unggah gambar** dan klik **Pilih gambar**.
2. Jika gambar berupa foto utuh, biarkan opsi **Gambar sudah dipotong khusus area wajah** tidak dicentang. Sistem akan mendeteksi lokasi wajah secara otomatis.
3. Jika gambar benar-benar hanya berisi satu wajah yang sudah di-crop, centang opsi tersebut agar proses deteksi lokasi wajah dilewati.
4. Amati hasil prediksi serta probabilitas kelas. Aktifkan Grad-CAM jika diperlukan.

Opsi crop hanya berlaku pada mode unggah gambar. Jika diaktifkan pada foto yang bukan citra wajah terpotong, model dapat menghasilkan prediksi yang tidak bermakna. Batas request unggahan adalah 5 MB (termasuk overhead), dengan maksimum 12 juta piksel.

### Pengaturan aplikasi

| Pengaturan | Fungsi |
| --- | --- |
| Resolusi 320 px | Analisis lebih ringan untuk komputer dengan kemampuan terbatas. |
| Resolusi 480 px | Pengaturan default, seimbang untuk demo. |
| Resolusi 640 px | Analisis frame lebih detail dengan potensi beban lebih tinggi. |
| Minimum confidence (default 50%) | Prediksi dengan skor tertinggi di bawah ambang ditandai tidak meyakinkan; tidak mengubah skor model. |
| Grad-CAM (default nonaktif) | Heatmap wajah terbesar; pada webcam diperbarui paling cepat setiap dua detik. |

Resolusi analisis mengatur lebar frame yang diproses, bukan resolusi video langsung atau dimensi input model. Untuk demo yang lebih ringan, gunakan 320/480 px dan nonaktifkan Grad-CAM ketika tidak diperlukan. Indikator laju pembaruan prediksi bukan FPS video kamera. Nilai confidence bukan probabilitas terkalibrasi; skor tinggi tidak menjamin prediksi benar.

## 10. Struktur proyek

```text
DeteksiEkspresiWajah_FINAL/
├── app.py
├── requirements.txt
├── README.md
├── MODEL_CARD.md
├── CHANGELOG.md
├── SHA256SUMS.txt
├── data/                 # Manifest dan metadata pembagian dataset
├── models/               # Bobot baseline dan best_model.pt
│   └── experiments/      # Checkpoint eksperimen UAS
├── notebooks/            # Notebook UTS, UAS, dan reproduksi
├── src/                  # Model, preprocessing, training, evaluasi, inferensi
├── static/               # CSS dan JavaScript
├── templates/            # Antarmuka HTML
├── tests/                # Unit test aplikasi
├── scripts/              # Script verifikasi proyek
└── reports/
    ├── uts/              # Hasil baseline
    ├── uas/              # Metrik, grafik, log, dan analisis kesalahan
    └── verification/     # Dokumentasi audit
```

## 11. Notebook dan pengujian (opsional)

| Notebook | Kegunaan |
| --- | --- |
| `UTS_DL_Deteksi_Ekspresi_Wajah_Final.ipynb` | Dokumentasi baseline UTS |
| `UAS_FER2013.ipynb` | Dokumentasi eksperimen UAS dengan output asli Colab |
| `UAS_FER2013_Reproduksi.ipynb` | Membaca hasil tersimpan dan opsi menjalankan ulang eksperimen |

Ketiga notebook berada di `notebooks/`. **Tidak diperlukan pelatihan ulang untuk menjalankan aplikasi.** Notebook reproduksi menggunakan `RETRAIN = False` secara default. Untuk reproduksi pelatihan, gunakan dataset yang sama, GPU Colab, dan sesuaikan path sesuai lingkungan. Simpan hasil reproduksi terpisah dari artefak asli.

Untuk menguji dependensi, unit test, dan artefak model secara lokal:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_release.py
```

Verifikasi artefak tidak menggantikan pengujian webcam dan browser secara langsung. Dokumentasi pemeriksaan tersedia di [`reports/verification/FINAL_AUDIT.md`](reports/verification/FINAL_AUDIT.md).

## 12. Pemecahan masalah

| Masalah | Solusi |
| --- | --- |
| `python` atau `py` tidak dikenali | Pastikan Python telah terinstal, tersedia di PATH, lalu buka ulang terminal. |
| `ModuleNotFoundError` | Instal ulang dependensi menggunakan interpreter `.venv` yang sama. |
| Model UTS muncul pada header | Periksa `models/best_model.pt`, lalu restart aplikasi. |
| Webcam tidak dapat diakses | Izinkan kamera di browser, periksa izin kamera Windows dan tutup aplikasi lain yang menggunakan kamera. |
| Webcam atau prediksi terasa berat | Gunakan resolusi analisis 320 px dan nonaktifkan Grad-CAM. Bandingkan dengan aplikasi Camera bawaan. |
| Wajah tidak terdeteksi | Perbaiki pencahayaan, posisi wajah, atau gunakan gambar dengan wajah yang jelas. |
| Port 5000 sudah digunakan | Hentikan server lain atau jalankan `$env:PORT = '5001'` sebelum `app.py`, kemudian buka `http://127.0.0.1:5001`. |
| Tampilan belum diperbarui | Muat ulang halaman dengan `Ctrl+F5`. |

## 13. Keterbatasan, privasi, dan etika

- Dataset memiliki ketidakseimbangan kelas dan kualitas citra yang bervariasi. Performa model berbeda pada setiap ekspresi; kelas fear masih memiliki F1-score lebih rendah dibanding kelas happy.
- Analisis orientasi menguji rotasi dan pergeseran citra dua dimensi, bukan pose kepala tiga dimensi atau fairness demografis.
- Prediksi dapat salah meskipun confidence tinggi. Grad-CAM menunjukkan kontribusi spasial pada prediksi, bukan bukti emosi sebenarnya atau sebab pasti keputusan model.
- Aplikasi berjalan pada server lokal dan tidak menyimpan gambar masukan ke disk. Gunakan kamera atau foto dengan persetujuan subjek, khususnya jika merekam atau membagikan hasil demo.
- Model tidak ditujukan untuk diagnosis, pengawasan, rekrutmen, penilaian siswa, atau keputusan berisiko tinggi terhadap individu.
- Aplikasi telah diuji secara fungsional oleh pengguna proyek. Pengukuran FPS independen, clean installation lintas platform, dan evaluasi eksternal belum dilakukan.

## 14. Sumber data dan dokumentasi

- Dataset: [FER-2013 — Kaggle (Manas Sambare)](https://www.kaggle.com/datasets/msambare/fer2013).
- Spesifikasi dan keterbatasan model: [`MODEL_CARD.md`](MODEL_CARD.md).
- Riwayat pengembangan: [`CHANGELOG.md`](CHANGELOG.md).
- Hasil evaluasi: [`reports/uas/logs/test_comparison.csv`](reports/uas/logs/test_comparison.csv).
- Analisis lima kesalahan: [`reports/uas/ANALISIS_LIMA_KESALAHAN.md`](reports/uas/ANALISIS_LIMA_KESALAHAN.md).
- Panduan dataset: [`data/README.md`](data/README.md).

Dataset mentah tidak disertakan dalam paket final. Notebook UTS mencatat lisensi DBCL 1.0 untuk sumber dataset; ketentuan lisensi dan hak publikasi ulang citra maupun bobot perlu diperiksa sebelum distribusi publik. Lisensi khusus kode proyek belum ditetapkan dalam paket ini. 

---

Dikembangkan sebagai proyek akademik mata kuliah **Pengantar Algoritma Deep Learning** — Tahap UTS dan UAS.
