# Model Card — ResNet18 Fine-tuning (FER-2013)

## Identitas dan tujuan
Checkpoint `models/best_model.pt`, terpilih berdasarkan validation macro-F1 0.6320046427650023. PyTorch, ResNet18 pralatih ImageNet, seluruh parameter fine-tuned, 11.180.103 parameter. Keluaran tujuh kategori ekspresi visual dalam urutan angry, disgust, fear, happy, neutral, sad, surprise. Untuk demonstrasi akademik, bukan inferensi emosi internal, identitas, kesehatan, atau penilaian individu.

## Data dan preprocessing
FER-2013 (Kaggle msambare/fer2013), manifest UTS 24.220 train / 2.692 val / 7.178 test. Citra grayscale 48×48; input model 112×112 tiga kanal grayscale, normalisasi mean [0.485,0.456,0.406], std [0.229,0.224,0.225]. Augmentasi train: horizontal flip, affine rotasi 12°, translasi 8%, skala 0.9–1.1. Tidak ada overlap hash piksel identik antarsplit; 86 entri tambahan duplikat internal test. Dataset tidak punya anotasi demografi atau pose 3D.

## Training
Seed 42, AdamW, LR awal 0.0001, weight decay 0.0001, batch 64, dropout 0.3, weighted CE, scheduler ReduceLROnPlateau, 15 epoch (terbaik 15). Colab CUDA, torch 2.14.1+cu130, Python 3.13.16 sesuai run_info asli. Baseline frozen dibandingkan dengan fine-tuning pada LR berbeda.

## Evaluasi
Test accuracy 0.6705210365; macro-F1 0.6483392681; weighted F1 0.6689971256; 4.813 benar / 2.365 salah. Per-class F1: angry 58.90%, disgust 62.16%, fear 48.42%, happy 87.31%, neutral 63.24%, sad 55.88%, surprise 77.93%. Sumber: reports/uas/logs/test_comparison.csv dan class_bias.csv. Validasi dipakai untuk seleksi; test lama UTS merupakan benchmark komparatif. Tidak ada uji eksternal atau estimasi ketidakpastian antarseed.

## Batasan
Generalization gap training/validation pada epoch 15 sekitar 15.23 pp. Skor softmax belum dikalibrasi; kesalahan dengan confidence >99% ditemukan. Fear recall hanya 44.24%. Rotasi dalam bidang ±15° menurunkan macro-F1; bukan pengukuran yaw/pitch. Tidak ada bukti fairness demografis. Webcam berbeda dari data FER-2013; angka test tidak berlaku otomatis untuk webcam. Haar cascade dapat melewatkan wajah. Grad-CAM merupakan atribusi spasial, bukan bukti kausal.

## Penggunaan dan privasi
Aplikasi lokal menerima foto atau webcam. Tidak menyimpan gambar ke disk. Crop manual hanya untuk citra wajah terpotong. Pengguna harus memiliki persetujuan subjek. Jangan gunakan untuk rekrutmen, diagnosis, evaluasi siswa, surveilans, atau keputusan berisiko tinggi. Cek lisensi dataset dan sumber sebelum publikasi. Model terpilih dipertahankan tanpa modifikasi atau pelatihan ulang.
