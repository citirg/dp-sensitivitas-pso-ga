# dp-sensitivitas-pso-ga

Program untuk Tugas Besar mata kuliah **Keamanan dan Privasi untuk Pengguna Teknologi Informasi** (S2 Ilmu Forensik, Telkom University).

Program ini merekonstruksi alur lima langkah pada paper rujukan, lalu membandingkan **PSO standar** dan **GA standar** dalam mencari budget ε tiap partisi sensitivitas:

> A. Majeed, C. Maple, and S. O. Hwang, "A Sensitivity-Aware and PSO-Driven Differential Privacy Method With Customized Budgets for Structured Data Perturbation," *IEEE Trans. Knowl. Data Eng.*, vol. 38, no. 5, pp. 2525–2540, May 2026. doi: 10.1109/TKDE.2026.3673144

Mahasiswa cukup menyiapkan data (CSV) dan berkas konfigurasi, lalu menjalankan satu perintah.

## Mulai cepat

```bash
git clone https://github.com/citirg/dp-sensitivitas-pso-ga.git
cd dp-sensitivitas-pso-ga
pip install -r requirements.txt

# coba dengan data contoh (200 record SINTETIS, bukan responden nyata)
python buat_contoh_primer.py
python dpkustom.py --config configs/contoh.json
```

Hasil tersimpan di `hasil/contoh/`.

## Mengolah data primer kelompok

1. Simpan hasil kuesioner sebagai `data/primer_raw.csv` (baris pertama berisi nama kolom).
2. Salin `configs/primer.json`, lalu sesuaikan nama kolomnya:

   | Kunci | Isi |
   |---|---|
   | `ei` | kolom explicit identifier, akan dihapus |
   | `nsa` | kolom non-sensitive attribute, akan dihapus |
   | `numeric_qid` | QID numerik (minimal 1; tugas meminta minimal 3) |
   | `categorical_qid` | QID kategorikal, termasuk `gender` (tugas meminta minimal 3) |
   | `sa` | satu sensitive attribute (kategorikal) |
   | `numeric_bounds` | batas bawah dan atas tiap QID numerik, **dari pengetahuan domain**, bukan dari data |

3. Jalankan:

   ```bash
   python dpkustom.py --config configs/primer.json
   ```

Folder `data/` dan `hasil/` sudah masuk `.gitignore`. **Jangan mengunggah data mentah responden ke repositori publik.**

## Data sekunder

```bash
python unduh_data.py          # membuat data/adult.csv, data/bank.csv, data/compas.csv
python dpkustom.py --config configs/adult.json
python dpkustom.py --config configs/bank.json
python dpkustom.py --config configs/compas.json
```

Bila unduhan otomatis gagal, unduh manual lalu simpan dengan nama di atas:

- Adult dan Bank Marketing (`bank-full.csv`): <https://archive.ics.uci.edu/>
- COMPAS (`compas-scores-two-years.csv`): <https://github.com/propublica/compas-analysis>

Kolom `sex` pada data asli diganti namanya menjadi `gender`. Untuk Adult, beri nama kolom seperti pada `unduh_data.py`.

Jumlah QID mengikuti paper (Adult 9, Bank Marketing 10, COMPAS 5) dan jumlah cluster juga (7, 10, 5). Pilihan QID-nya sendiri adalah pilihan program ini, karena paper tidak mencantumkan daftarnya; silakan ubah di `configs/`.

## Keluaran

| Berkas | Isi |
|---|---|
| `elbow.png` | grafik metode elbow dan titik siku |
| `partisi.csv` | cluster, jarak ke pusat, proximity label, dan partisi tiap record |
| `optimasi.csv` | ε\*, α\*, terbaik, terburuk, rata-rata, simpangan baku, waktu, dan p-value Wilcoxon rank-sum PSO vs GA |
| `optimasi_semua_run.csv` | hasil tiap run independen |
| `konvergensi.png` | kurva konvergensi rata-rata PSO dan GA tiap partisi |
| `TP_*.csv` | data hasil penambahan noise tiap metode |
| `metrik.csv` | tujuh metrik: MAE, TVD, CErate, QErate, SADR, AA, DRC |
| `ringkasan.md` | semua tabel di atas dalam satu berkas |

Metode yang dibandingkan: **Fixed-ε** (satu ε untuk seluruh data), **PSO-DP**, dan **GA-DP**.

## Pengaturan

Semua pengaturan dapat ditulis di berkas konfigurasi. Beberapa juga tersedia sebagai opsi baris perintah (`--runs`, `--pop`, `--iters`, `--seed`, `--k`).

| Kunci | Bawaan | Arti |
|---|---|---|
| `k` | `null` | jumlah cluster; `null` berarti memakai titik siku elbow |
| `k_max` | 10 | k terbesar yang dicoba pada elbow |
| `eps_min`, `eps_max` | 0.01, 1.0 | rentang pencarian ε |
| `fixed_eps` | `[0.01, 0.1, 1.0]` | nilai ε untuk baseline Fixed-ε |
| `runs`, `pop`, `iters` | 30, 20, 50 | run independen, ukuran populasi/swarm, iterasi/generasi |
| `noise_reps` | 5 | metrik dirata-rata atas sekian kali penambahan noise |
| `alpha_rho_h` | 0.5 | α untuk partisi sensitivitas tinggi (cost-nya tidak bergantung pada α) |
| `delta_f_scale` | 1.0 | pengali sensitivitas numerik, lihat catatan di bawah |
| `seed` | 1 | seed semua bilangan acak |

PSO dan GA memakai ukuran populasi dan jumlah iterasi yang sama, sehingga jumlah evaluasi cost function keduanya sama.

- PSO: global-best, w = 0,7298, c1 = c2 = 1,4962, kecepatan dibatasi 20% rentang.
- GA: berkode real, seleksi turnamen 3, crossover aritmetika (pc = 0,8), mutasi Gaussian (pm = 0,1), elitisme 1 individu.

## Catatan interpretasi (penting untuk laporan)

Paper tidak merinci beberapa hal, sehingga program ini mengambil pilihan berikut. Hasilnya **tidak akan sama persis** dengan angka pada paper.

1. **Sensitivitas numerik.** Tiap QID numerik dinormalisasi ke [0, 1] memakai `numeric_bounds`, lalu tiap nilai diberi noise Laplace dengan skala `|Xnu| / (α·ε)`. Ini akuntansi yang ketat (sensitivitas = rentang penuh), sehingga pada ε ≤ 1 noise-nya besar dan utilitas semua metode rendah. `delta_f_scale < 1` mengecilkan noise, tetapi jaminan ε-DP-nya tidak lagi berlaku untuk rentang penuh; jelaskan bila dipakai.
2. **Mekanisme eksponensial.** Kandidat keluaran adalah semua kombinasi QID kategorikal yang ada di T. Skor `u(x, r)` = jumlah atribut yang sama antara kombinasi asli dan kandidat, dengan Δu = |Xca|. Himpunan kandidat bergantung pada data.
3. **Pembagian budget.** ε_nu = α·ε dibagi rata ke semua QID numerik, ε_ca = (1 − α)·ε untuk satu kali mekanisme eksponensial. Total tiap record ε (komposisi sekuensial); antarpartisi berlaku komposisi paralel.
4. **Cost function.** L_utility dihitung dalam bentuk tertutup (pendekatan), bukan simulasi: error rata-rata numerik ≈ 2b/√(πn), dan error frekuensi kategorikal memakai nilai harapan frekuensi setelah mekanisme eksponensial. L_privacy = exp(ε) − 1.
5. **Parameter PSO.** Nilai Tabel VI paper tidak dipakai; yang dipakai adalah nilai standar di atas.
6. **Clustering dan partisi** dihitung dari data asli tanpa noise, seperti pada paper. Langkah ini sendiri tidak dilindungi DP.
7. **Metrik.** CErate: SVM linear dilatih pada T_P dan diuji pada data asli. SADR: penyerang mengetahui kombinasi QID kategorikal target. AA: pohon keputusan dilatih pada T_P untuk menebak SA dari QID asli. DRC: bagian nilai QID kategorikal yang tidak berubah. QE_cat memuat kueri kategori paling jarang, sehingga error relatifnya bisa jauh di atas 1.

## Isi repositori

```
dpkustom.py            program utama (lima langkah + evaluasi)
unduh_data.py          pengunduh data sekunder
buat_contoh_primer.py  pembuat data contoh sintetis (data/contoh_primer.csv)
configs/               konfigurasi tiap dataset
```

## Gambar LaTeX standalone

Untuk laporan di Overleaf, jalankan `dpkustom_latex.py` sebagai pengganti `dpkustom.py` (opsinya sama):

```bash
python dpkustom_latex.py --config configs/primer.json
```

Selain semua keluaran di atas, folder `hasil/<nama>/` akan berisi `gambar_elbow.tex` dan `gambar_konvergensi.tex` (pgfplots, `\documentclass{standalone}`). Unggah kedua berkas itu ke proyek Overleaf, lalu panggil dengan `\includestandalone`.
