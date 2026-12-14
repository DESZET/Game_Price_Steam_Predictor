# Evaluasi harga dan diskon Steam Indonesia

Versi `steam-price-discount-v2`. Hasil utama berasal dari [evaluasi v2](evaluation_metrics.json) dan hasil terdahulu dari [audit v1](audit_hasil_model.md). Uji ablasi dilakukan terpisah menggunakan [dataset bersih v2](ml_ready_steam_clean.csv). Seluruh nilai rupiah dibulatkan ke satuan terdekat.

## Bab III — Metode

Data mencakup 12.595 pengamatan atas 713 game dari 11 Desember 2024 sampai 12 Mei 2026. Tanggal permintaan API hanya menentukan batas pencarian. Rentang penelitian mengikuti catatan yang tersedia setelah penyaringan. Sampel ini tidak mewakili semua game Steam.

Harga aktual (`price_idr`) adalah harga yang ditawarkan setelah potongan. Harga normal (`price_normal`) adalah harga acuan sebelum potongan. Karena urutan dalam satu hari tidak tersedia, penelitian mengambil harga aktual terendah yang tercatat untuk setiap pasangan game dan tanggal. Aturan ini mengurangi 76 baris dan berpotensi menurunkan estimasi harga dibandingkan penggunaan harga penutupan.

### Prediksi per catatan

Sebanyak 10.049 baris sampai 18 Februari 2026 digunakan untuk pelatihan dan 2.546 baris sejak 19 Februari untuk pengujian. Tanggal dan harga normal pada catatan yang diuji diasumsikan tersedia. Setelah suatu catatan teramati, nilainya dapat digunakan sebagai riwayat catatan berikutnya. Model tidak memprediksi kapan perubahan harga berikutnya terjadi.

Statistik harga normal memakai maksimal 30 catatan terdahulu per game. Lag harga mengacu pada harga normal tujuh catatan sebelumnya. Statistik maksimum, median dan frekuensi diskon menggunakan seluruh riwayat setelah digeser satu catatan untuk mengecualikan baris aktif. Jarak sejak diskon terakhir menggunakan hari kalender. Persentase diskon sebelumnya menggantikan jumlah rekomendasi yang tidak memiliki riwayat bertanggal. Tanggal rilis tersedia untuk 669 game. Nilai usia yang hilang diisi menggunakan median data latih.

Random Forest menggunakan 15 fitur, 300 pohon, kedalaman maksimum 15 dan minimal tiga sampel per daun. HistGradientBoosting menggunakan 13 fitur, 300 iterasi, kedalaman maksimum 5 dan laju belajar 0,05. Keduanya mengerjakan target terpisah. Decision Tree pembanding memakai kedalaman maksimum 8 untuk regresi dan 5 untuk klasifikasi.

### Uji ablasi fitur diskon sebelumnya

Uji ablasi mengukur perubahan kinerja ketika informasi dari satu fitur dinonaktifkan. Pada v1, `log_recommendations` bernilai nol pada seluruh data latih. Pada v2, posisinya digantikan oleh `previous_discount_pct`. Setelah mengurutkan data berdasarkan tanggal, [kode pembentukan fitur](model_pipeline.py#L77) mengambil persentase diskon satu catatan sebelumnya untuk game yang sama.

```python
df["previous_discount_pct"] = df.groupby("app_id")["discount_pct"].shift()
```

Random Forest dilatih dua kali pada 10.049 baris latih dan dievaluasi pada 2.546 baris uji yang sama. Pada percobaan pertama, nilai `previous_discount_pct` di seluruh baris latih dan uji diganti dengan nol agar kolom tetap ada tetapi tidak membawa informasi. Pada percobaan kedua, nilai historis digunakan. Kedua percobaan mempertahankan 14 fitur lainnya, parameter model, batas waktu, prosedur imputasi dan `random_state=42`. Model dilatih ulang pada setiap percobaan.

### Simulasi kalender

Model kalender dilatih terpisah dengan 11 fitur. Random Forest mengestimasi rasio harga mendatang terhadap harga normal yang diketahui pada tanggal acuan. HistGradientBoosting mengestimasi peluang adanya diskon pada tanggal sasaran. Titik pertama adalah harga yang diketahui, diikuti 11 estimasi untuk tanggal 1 setiap bulan. Harga terakhir dianggap tetap berlaku sampai ada catatan baru. Diskon di tengah bulan bisa terlewat.

Untuk simulasi, pelatihan dibatasi sampai 30 April 2025. Riwayat dibekukan pada 1 Mei 2025 dan target terakhir jatuh pada 1 April 2026. Dari 489 game, 448 memiliki minimal dua tanggal riwayat sebelum tanggal acuan. Evaluasi mencakup 4.928 prediksi mendatang. Model kalender aplikasi kemudian dilatih ulang dengan data sampai 12 Mei 2026.

## Bab IV — Hasil

Harga aktual rata-rata Rp254.005 dengan median Rp184.499 dan rentang Rp6.999–Rp1.149.000. Dari 12.595 catatan, 6.113 memiliki diskon (48,54%) dan 6.482 tanpa diskon. Rata-rata potongan pada catatan yang berdiskon adalah 50,10%. Persentase ini dihitung per catatan perubahan harga, sehingga tidak menunjukkan proporsi hari berdiskon.

| Regresi per catatan | MAE | RMSE | R² |
|---|---:|---:|---:|
| Regresi linear | Rp55.921 | Rp77.692 | 0,8675 |
| Decision Tree | Rp17.793 | Rp48.739 | 0,9479 |
| Random Forest | Rp10.979 | Rp29.085 | 0,9814 |

MAE Random Forest dengan bobot sama per game mencapai Rp11.144. Saat diskon, MAE mencapai Rp17.447 dibandingkan Rp4.953 saat harga normal. Harga normal dan persentase diskon sebelumnya menyumbang 64,86% dan 19,18% dari kepentingan fitur Random Forest.

### Mengapa R² Random Forest meningkat dari 0,9458 menjadi 0,9814?

**Informasi diskon sebelumnya menjelaskan sebagian besar peningkatan yang terlihat.** Perbandingan antarversi dan uji ablasi menjawab dua pertanyaan berbeda.

| Versi | Catatan uji | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| v1 | 2.554 | Rp21.830 | Rp49.648 | 0,9458 |
| v2 | 2.546 | Rp10.979 | Rp29.085 | 0,9814 |

Kedua versi memakai parameter Random Forest yang sama. Namun, v2 menyatukan catatan pada tanggal yang sama dan memperbarui usia game. Jumlah data berubah dari 12.671 menjadi 12.595 catatan. Karena itu, selisih R² antarversi sebesar 0,0356 belum dapat dikaitkan seluruhnya dengan satu fitur.

#### Hasil uji ablasi pada data v2 yang sama

| Informasi diskon sebelumnya | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dinonaktifkan dengan nilai konstan | Rp21.579 | Rp49.244 | 0,9468 |
| Diaktifkan dengan nilai historis | Rp10.979 | Rp29.085 | 0,9814 |

Ketika informasi diskon sebelumnya diaktifkan, **R² naik 0,0347, MAE turun 49,12% dan RMSE turun 40,94%**. Perubahan dihitung sebelum pembulatan. Angka 19,18% pada kepentingan fitur menunjukkan porsi kontribusi fitur terhadap penurunan ketidakmurnian simpul pohon. Besarnya kenaikan R² diukur secara terpisah melalui uji ablasi.

#### Pola perubahan harga yang dipelajari model

Dari 2.546 catatan uji, 97 merupakan catatan pertama suatu game. Analisis transisi menggunakan 2.449 catatan sisanya. Tabel berikut diperoleh dengan menghitung pasangan status sebelumnya dan status aktual per game.

| Status sebelumnya | Kini normal | Kini diskon | Total | Berganti status |
|---|---:|---:|---:|---:|
| Normal | 30 | 1.141 | 1.171 | 97,44% |
| Diskon | 1.267 | 11 | 1.278 | 99,14% |
| Total | 1.297 | 1.152 | 2.449 | 98,33% |

Sebanyak 2.408 dari 2.449 catatan berganti status. Data ITAD mencatat perubahan harga, sehingga satu periode diskon dapat menghasilkan dua catatan berurutan saat diskon dimulai dan berakhir. Sebagai ilustrasi, game berharga normal Rp500.000 bisa turun ke Rp250.000 saat diskon 50%, lalu kembali ke Rp500.000 pada catatan berikutnya. Jika harga normal diketahui, status sebelumnya membantu model memperkirakan apakah harga aktual akan mendekati harga normal atau lebih rendah.

Angka 98,33% mengukur frekuensi pergantian status pada catatan yang memiliki riwayat. Angka ini tidak menunjukkan peluang diskon besok atau bulan depan. Besarnya potongan juga tetap sulit diperkirakan, sebagaimana terlihat dari MAE yang lebih tinggi saat diskon.

#### Risiko kebocoran data dan makna R²

Pergeseran per game mengecualikan diskon pada baris target dari `previous_discount_pct`. Setelah satu catatan uji teramati, diskonnya dapat menjadi masukan untuk catatan uji selanjutnya. Prosedur ini sesuai untuk prediksi berurutan selama riwayat tersebut benar-benar tersedia. Dalam simulasi kalender, riwayat dibekukan pada tanggal acuan agar hasil masa depan tidak masuk ke fitur.

R² sebesar 0,9814 berarti model menjelaskan sekitar 98,14% variasi harga aktual pada data uji per catatan dengan harga normal diketahui. Nilai ini tidak mengukur persentase prediksi yang tepat maupun kemampuan menentukan tanggal diskon. Untuk memperkirakan harga pada awal bulan mendatang, hasil yang relevan adalah R² kalender sebesar 0,5594.

### Klasifikasi diskon per catatan

| Klasifikasi per catatan | ROC-AUC | Akurasi | F1 |
|---|---:|---:|---:|
| Membalik status diskon sebelumnya | 0,9829 | 95,40% | 0,9512 |
| Decision Tree | 0,9869 | 97,37% | 0,9729 |
| HistGradientBoosting | 0,9921 | 97,56% | 0,9750 |

HistGradientBoosting menghasilkan 1.207 positif benar, 1.277 negatif benar, 41 positif palsu dan 21 negatif palsu. Presisi mencapai 96,71% dan recall 98,29%. Pada 97 catatan pertama game, AUC turun menjadi 0,6673. Pada 2.449 catatan dengan riwayat, akurasi aturan pembalikan status (98,33%) sedikit mengungguli model (98,08%). Pola bergantian antara harga normal dan diskon menjelaskan mengapa pembanding sederhana pun kuat.

AUC meningkat dari 0,9872 pada v1 menjadi 0,9921 pada v2. Perbandingan ini bersifat deskriptif karena aturan pemilihan baris dan fitur berubah. Uji ablasi di atas hanya mengukur pengaruh fitur pada regresi harga. Pengembangan v2 mempertimbangkan hasil evaluasi sebelumnya. Konfirmasi independen memerlukan periode baru.

### Hasil simulasi kalender

| Simulasi kalender | MAE | RMSE | R² | AUC diskon | Akurasi | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Pertahankan harga dan status awal | Rp92.623 | Rp168.150 | 0,3484 | 0,4996 | 54,24% | 0,3127 |
| Model kalender | Rp88.032 | Rp138.273 | 0,5594 | 0,5276 | 58,73% | 0,0635 |

MAE kalender membaik sekitar 4,96% terhadap pembanding. Klasifikasi hanya mendeteksi 69 dari 2.038 kejadian diskon (recall 3,39%). F1 lebih rendah daripada pembanding. Peluang diskon bulanan masih eksperimental.

### Simulasi keputusan pembelian

Sistem memilih tanggal paling awal jika harga estimasi minimum sama. Sistem menyarankan menunggu bila estimasi penghematan melebihi 5%. Harga rata-rata bila langsung membeli mencapai Rp276.650, menunggu satu bulan Rp301.660 dan mengikuti saran Rp185.718. Harga minimum rata-rata jika seluruh tanggal sudah diketahui mencapai Rp135.170. Tanggal minimum pilihan model sesuai dengan salah satu tanggal termurah pada 49,11% game, termasuk harga seri.

Dari 448 game, sistem menyarankan menunggu untuk 303 game. Dibandingkan langsung membeli, 222 game lebih murah, 218 sama dan 8 lebih mahal. Rata-rata penghematan Rp90.931 per game dengan median Rp0. Selisih dihitung sebelum pembulatan.

## Bab V — Kesimpulan dan batasan

Uji ablasi menunjukkan bahwa ketika informasi diskon sebelumnya diaktifkan, R² Random Forest meningkat dari 0,9468 menjadi 0,9814 pada data uji yang sama. Temuan ini konsisten dengan pola pergantian status diskon pada 98,33% catatan yang memiliki riwayat. Perbedaan antara nilai awal 0,9458 dan 0,9468 berasal dari dua pembanding yang berbeda. Nilai pertama merupakan hasil v1, sedangkan nilai kedua merupakan hasil v2 dengan fitur diskon sebelumnya dinonaktifkan.

Model kuat dalam memperkirakan harga dan status diskon pada catatan perubahan dengan harga normal yang diketahui. Hasil tersebut tidak dapat digeneralisasi menjadi akurasi rekomendasi bulanan. Simulasi kalender hanya memakai satu tanggal acuan. Saat itu data latih hanya mencakup horizon sampai tiga bulan, sehingga estimasi bulan keempat hingga kesebelas merupakan ekstrapolasi. Hasil penghematan perlu diuji ulang pada beberapa tanggal acuan baru dengan riwayat yang lebih panjang sebelum dijadikan dasar klaim manfaat bagi pengguna.
