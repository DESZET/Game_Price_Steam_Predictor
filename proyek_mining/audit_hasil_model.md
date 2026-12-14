# Pemeriksaan ulang hasil model Steam

> Arsip v1. Untuk angka dan metode terbaru gunakan [evaluasi v2](hasil_evaluasi_v2.md).

Data berasal dari `dataset_steam/ml_ready_dataset.csv`. Fitur dihitung ulang menggunakan `build_features` setelah filter toko Steam dan harga Rp1–Rp5.000.000. Prediksi menggunakan kedua model tersimpan dalam folder GAME_PREDICTION pada revisi f3c37cd. Model pembanding dilatih ulang pada pembagian waktu yang sama. Model utama dan dataset tidak ditimpa.

## Cakupan data

Dari 184.451 baris sumber, 12.671 catatan dari 713 game lolos filter. Rata-rata ada 17,77 catatan per game, dengan median 21. Sebanyak 264 game memiliki kurang dari 15 catatan. Seluruh baris akhir memiliki harga reguler positif.

| Bagian | Periode | Catatan | Game |
|---|---|---:|---:|
| Latih | 11 Desember 2024 sampai 18 Februari 2026 | 10.117 | 616 |
| Uji | 19 Februari sampai 12 Mei 2026 | 2.554 | 680 |

Sebagian game muncul pada kedua bagian. Sebanyak 97 game pertama kali muncul saat pengujian.

| Statistik | Hasil |
|---|---:|
| Harga reguler rata-rata per catatan | Rp339.853 |
| Harga aktual rata-rata per catatan | Rp254.437 |
| Median harga aktual | Rp186.299 |
| Rata-rata harga aktual dengan bobot sama per game | Rp263.658 |
| Catatan berdiskon | 6.119 (48,29%) |
| Rata-rata besaran diskon termasuk nilai nol | 24,18% |
| Rata-rata besaran diskon saat ada diskon | 50,08% |

Harga aktual adalah harga yang tercatat setelah memperhitungkan potongan. Frekuensi di atas berbasis catatan perubahan harga. Durasi tiap harga berlaku tidak menjadi bobot.

## Regresi harga pada 2.554 catatan uji

| Metode | MAE | RMSE | R² | Rata-rata MAE per game |
|---|---:|---:|---:|---:|
| Linear Regression | Rp78.936 | Rp107.459 | 0,7461 | Rp75.357 |
| Decision Tree, kedalaman 8 | Rp29.740 | Rp67.808 | 0,8989 | Rp27.589 |
| Random Forest, 300 pohon, kedalaman 15, minimal 3 sampel per daun | Rp21.830 | Rp49.648 | 0,9458 | Rp20.420 |

Kolom terakhir merata-ratakan MAE masing-masing dari 680 game uji dengan bobot yang sama. MAE utama memberi bobot yang sama kepada setiap catatan.

Harga aktual rata-rata pada data uji sebesar Rp253.611 dan prediksi rata-rata Random Forest sebesar Rp257.960. Model rata-rata menaksir Rp4.349 terlalu tinggi. Median galat absolut Rp6.344. MAE saat diskon Rp31.447 dan saat harga normal Rp12.924.

## Klasifikasi status diskon

Target positif adalah potongan di atas 0%. Akurasi, presisi, recall dan F1 menggunakan ambang 0,50. AUC mengukur kemampuan mengurutkan catatan positif di atas catatan negatif pada berbagai ambang.

| Metode | AUC-ROC | Akurasi | Presisi | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Decision Tree, kedalaman 5 | 0,9587 | 89,86% | 97,45% | 81,03% | 88,48% |
| HistGradientBoosting, maksimum 300 iterasi, kedalaman 5, laju belajar 0,05 | 0,9872 | 94,64% | 96,50% | 92,18% | 94,29% |

HistGradientBoosting mengidentifikasi 1.132 dari 1.228 catatan berdiskon. Ada 96 diskon terlewat dan 41 prediksi diskon yang keliru.

### Pembanding eksploratif untuk pola perubahan harga

Aturan sederhana memprediksi status kebalikan dari catatan sebelumnya pada game yang sama. Untuk catatan pertama, skornya menggunakan proporsi diskon data latih (0,48344). Aturan dirumuskan setelah melihat pola data uji sehingga perlu diuji lagi pada periode baru.

| Sampel | Jumlah | Akurasi aturan | Akurasi HistGradientBoosting | AUC aturan | AUC HistGradientBoosting |
|---|---:|---:|---:|---:|---:|
| Semua catatan uji | 2.554 | 95,11% | 94,64% | 0,9797 | 0,9872 |
| Ada catatan sebelumnya | 2.457 | 98,01% | 95,12% | 0,9807 | 0,9893 |
| Catatan pertama game baru | 97 | 21,65% | 82,47% | 0,5000 | 0,6291 |

Pola pergantian status sangat kuat. AUC model paling tinggi secara keseluruhan, tetapi aturan sederhana lebih sering benar pada ambang 0,50. Untuk 97 catatan pertama, 76 di antaranya berdiskon. Sampel ini kecil dan distribusi kelasnya berbeda dari keseluruhan data uji.

## Hasil per bulan uji

| Periode 2026 | Catatan | MAE Random Forest | Akurasi HistGradientBoosting |
|---|---:|---:|---:|
| 19–28 Februari | 256 | Rp12.446 | 99,22% |
| Maret | 1.321 | Rp20.959 | 94,25% |
| April | 687 | Rp26.860 | 92,14% |
| 1–12 Mei | 290 | Rp22.169 | 98,28% |

## Implikasi untuk skripsi

- Pengujian mengukur satu catatan berikutnya dengan riwayat yang diperbarui setelah tiap observasi. Harga reguler pada tanggal uji tersedia sebagai masukan. Pengujian ini belum mengukur ketepatan bulan termurah untuk 12 bulan sekaligus.
- Dua kolom dari 15 masukan regresi dan 13 masukan klasifikasi bernilai konstan pada data latih. Usia game diisi 3 tahun dan log rekomendasi diisi 0. Data ini tidak dapat menunjukkan pengaruh kedua variabel.
- Ada 76 baris tambahan dengan kombinasi game dan tanggal yang sudah muncul. Delapan catatan uji memiliki tanggal sama dengan catatan sebelumnya. Saat delapan baris itu dikeluarkan dari penilaian kelompok yang punya riwayat, akurasi aturan tetap 98,12% dan model 95,14%. Gunakan waktu lengkap untuk memastikan urutan perubahan intrahari.
- Untuk menguji manfaat rekomendasi, tetapkan tanggal awal, bekukan informasi yang tersedia saat itu, lalu bandingkan harga pada bulan yang disarankan dengan harga beli langsung dan harga minimum yang benar-benar terjadi selama 12 bulan berikutnya.
