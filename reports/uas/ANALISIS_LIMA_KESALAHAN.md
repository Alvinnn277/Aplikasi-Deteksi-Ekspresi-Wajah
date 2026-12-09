# Analisis visual lima kesalahan aktual

Sumber: logs/five_errors.csv dan figures/five_errors_gradcam.png, eksperimen UAS asli. Confidence adalah skor softmax, bukan ukuran kepastian yang terkalibrasi. Observasi berikut adalah hipotesis visual, bukan bukti penyebab kausal atau penetapan emosi sebenarnya.

| Sampel | Aktual → Prediksi | Skor | Hipotesis visual |
|---|---|---:|---|
| PrivateTest_97558106.jpg | surprise → happy | 99.9947% | Mulut tampak menyerupai senyum dengan gigi terlihat; heatmap kuat sekitar hidung dan mulut. Label ekspresi berpotensi ambigu. |
| PrivateTest_67293139.jpg | fear → angry | 99.9819% | Alis berkerut dan gigi terlihat; heatmap meliputi hidung, pipi dan mulut, ciri yang mungkin tumpang tindih dengan kelas angry. |
| PrivateTest_29418341.jpg | neutral → sad | 99.9491% | Kepala sedikit menunduk dan mata menyipit; heatmap dominan di tengah wajah. Bayangan dan kualitas gambar dapat berkontribusi. |
| PublicTest_82715678.jpg | sad → angry | 99.9376% | Mulut terbuka lebar dan alis berkerut, heatmap dominan di sekitar hidung dan mulut. Kemiripan raut visual dapat memicu salah klasifikasi. |
| PrivateTest_66928656.jpg | angry → disgust | 99.8550% | Wajah menyamping, kacamata menutupi sebagian area mata, heatmap kuat di hidung dan mulut. Pose/oklusi dan kemiripan raut mungkin berkontribusi. |

Kelima sampel dipilih dari prediksi salah dengan confidence tinggi dan kelas aktual beragam. Hasil tidak representatif untuk semua kesalahan. Tidak mengubah label dataset. Perlu dicatat bahwa threshold 50% maupun tinggi tidak menjamin kebenaran prediksi.
