# Changelog

## FINAL 1.0
- Menggabungkan source code v2 yang diuji pengguna, notebook UTS/UAS asli, checkpoint dan semua hasil eksperimen aktual UAS; memulihkan grafik UTS asli.
- Menjaga semua file source aplikasi dan pipeline asli byte-identik. Tidak mengubah bobot, algoritma, UI, atau hasil eksperimen.
- Menghapus cache Python dari paket; memisahkan bukti smoke/historis dari hasil penuh UAS. Tidak memasukkan venv atau dataset mentah.
- Memperbarui README, model card, audit, data README; menambah salinan notebook reproduksi dengan mode baca hasil default dan skrip verifikasi offline.

## Aplikasi v2
- Memisahkan video langsung dari inferensi; overlay metadata, analisis berkala, pilihan 320/480/640 px.
- Mode unggah terpisah, crop wajah khusus upload, penjelasan threshold, Grad-CAM default off dan interval minimal dua detik untuk webcam.
- Tetap memakai checkpoint hasil UAS; tidak melatih ulang.

## UAS eksperimen
- Advanced CNN, grid search, ablation, transfer learning ResNet18, evaluasi, analisis bias/robustness, Grad-CAM dan lima contoh salah.
- ResNet18 fine-tuning terpilih berdasarkan validation macro-F1.

## UTS
- Manifest split FER-2013, MLP dan CNN sederhana, evaluasi baseline.
