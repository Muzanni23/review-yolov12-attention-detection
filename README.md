# Review kritis: YOLOv12, detektor objek real-time berbasis attention

Review paper *YOLOv12: Attention-Centric Real-Time Object Detectors* (Tian, Ye, Doermann, 2025; arXiv:2502.12524) untuk mata kuliah Advanced Computer Vision, Magister Teknik Informatika, Universitas Pamulang.

Penulis: Ahmad Muzanni, NIM 251012000041.

Situs interaktif: https://muzanni23.github.io/review-yolov12-attention-detection/ (GitHub Pages, sumber: branch `main`, folder `/docs`).

Artikel blog: https://ahmadmuzanni.hashnode.dev/review-paper-yolov12-apakah-attention-sudah-secepat-cnn-di-detektor-real-time (Hashnode, ringkasan review dengan tautan ke situs dan repositori ini).

## Tiga pertanyaan inti

**1. Masalah apa yang diselesaikan?**
Attention memodelkan gambar lebih baik daripada konvolusi, tetapi biayanya tumbuh kuadrat terhadap jumlah token dan akses memorinya boros. Karena itu detektor real-time seperti YOLO bertahan pada CNN. Paper ingin tahu apakah attention bisa dipakai di YOLO tanpa mengorbankan kecepatan.

**2. Metode apa yang diusulkan, dan mengapa?**
Tiga perubahan: *area attention* (peta fitur dipotong menjadi l = 4 area, sehingga pasangan token turun dari n² menjadi n²/l), *R-ELAN* (residual berskala 0,01 dan agregasi fitur yang lebih hemat, agar model besar bisa dilatih), dan penyesuaian arsitektur agar attention cocok untuk deteksi (FlashAttention, tanpa positional encoding, rasio MLP 1,2, Conv+BatchNorm, konvolusi separabel 7×7).

**3. Seberapa berhasil?**
Berhasil sebagian. Akurasi (mAP50:95 COCO val) naik 0,4 sampai 1,2 poin dari YOLO11 di kelima skala, dan unggul atas RT-DETR. Kecepatannya tidak lebih baik: latensi YOLOv12 lebih tinggi 3,4% sampai 9,3% daripada YOLO11 pada T4 dengan TensorRT FP16. Paper sendiri menyebutnya "comparable".

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `docs/index.html` | Situs review (satu halaman, tanpa build). Demo area attention, panggung empat langkah pada bagian Metode (attention penuh, area l = 4, biaya turun, lalu kenyataan latensinya), dan grafik akurasi terhadap latensi yang bisa diutak-atik. |
| `docs/laporan-review-yolov12-ahmad-muzanni.pdf` | Salinan laporan PDF yang dibuka dan diunduh lewat tombol di situs (GitHub Pages hanya menyajikan folder `/docs`). |
| `verifikasi/measure_fused.py` | Skrip pengukuran sendiri: parameter dan GFLOPs YOLOv12 N/S/M/L/X dari konfigurasi repo resmi, di CPU. |
| `Laporan Review Paper YOLOv12 - Ahmad Muzanni.pdf` | Laporan tertulis lengkap (24 halaman) dengan cover UNPAM, daftar isi, dan lampiran verifikasi angka. |
| `Tugas_Review_YOLOv12_251012000041.zip` | Paket tugas, sama dengan isi repositori ini: laporan PDF, README, situs (versi terbaru dengan panggung Metode), dan skrip verifikasi. |

## Verifikasi mandiri

Hanya klaim yang bisa diukur tanpa GPU dan tanpa melatih ulang yang saya periksa: jumlah parameter, GFLOPs, dan letak modul attention. Hasilnya cocok dengan tabel "Turbo (default)" di README repo resmi (commit `64d5ffc`), dan berbeda dari tabel Paper v1 karena konfigurasi bawaan repo adalah varian Turbo. Angka mAP dan latensi T4 tidak bisa saya verifikasi di sini. Penjelasan dan tabelnya ada di bagian "Verifikasi mandiri" pada situs.

Menjalankan ulang:

```bash
git clone https://github.com/sunsmarterjie/yolov12
pip install torch pyyaml
python3 -I verifikasi/measure_fused.py ./yolov12
```

## Catatan lisensi dan versi

- Kode resmi YOLOv12 berlisensi AGPL-3.0. Tidak ada kode dari repo tersebut yang disalin ke sini; skrip pengukuran ditulis sendiri dan hanya membaca konfigurasinya.
- Angka paper dikutip dari PDF arXiv v1 (18 Februari 2025); nomor halaman pada situs merujuk ke versi itu. Versi akhir (NeurIPS) bisa berbeda.
- Repositori ini belum memakai lisensi. Tanpa lisensi, semua hak cipta tetap pada penulis.
