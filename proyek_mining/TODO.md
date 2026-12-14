# Checklist menuju sidang

## Wajib

- [ ] Cabut/regenerasi ITAD API key dan DagsHub token yang pernah tersimpan di berkas atau Git history.
- [x] Latih ulang model v2 dengan Python lokal
  `python 01_train.py --input dataset_steam/ml_ready_dataset.csv --no-plot`
- [ ] Periksa `evaluation_metrics.json`; ganti seluruh angka hasil lama pada naskah dengan angka dari run terbaru.
- [x] Pisahkan evaluasi per catatan dan simulasi kalender dalam [hasil evaluasi v2](hasil_evaluasi_v2.md).
- [ ] Pastikan jumlah baris, game, rentang tanggal, fitur, parameter, dan batas tanggal split di Bab IV sesuai JSON dan dataset.
- [x] Muat model v2 dari aplikasi lokal dan verifikasi 713 game.
- [ ] Verifikasi harga Steam langsung, kondisi Steam tidak tersedia dan tampilan pada Space setelah deploy.
- [ ] Uji pada periode baru sebelum mengandalkan estimasi diskon bulanan.
- [ ] Perbarui lampiran kode dan unggah ulang PDF setelah metode dan hasil diselaraskan.

## Sebelum deployment

- [ ] Tambahkan `ITAD_API_KEY` sebagai secret environment di layanan deploy bila pencarian histori ITAD diperlukan.
- [ ] Pastikan file model, dataset bersih, `app.py`, `model_pipeline.py`, `Dockerfile`, dan requirements ikut terunggah.
- [ ] Regenerasi `dvc.lock` setelah pipeline baru berhasil dijalankan.
