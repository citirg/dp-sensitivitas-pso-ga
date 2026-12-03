#!/usr/bin/env python3
"""Membuat data/contoh_primer.csv: data SINTETIS (bukan responden nyata) untuk mencoba program."""
import os

import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(2026)
n = 200
usia = np.clip(rng.normal(27, 7, n).round(), 18, 60).astype(int)
lama = np.clip(rng.gamma(2.0, 9, n).round(), 1, 120).astype(int)
frek = np.clip(rng.poisson(1 + lama / 12, n), 0, 40)
gender = rng.choice(["Laki-laki", "Perempuan"], n, p=[0.55, 0.45])
pendidikan = rng.choice(["SMA", "D3", "S1", "S2"], n, p=[0.25, 0.1, 0.5, 0.15])
pekerjaan = rng.choice(["Mahasiswa", "Karyawan swasta", "ASN", "Wirausaha"], n, p=[0.4, 0.35, 0.1, 0.15])
provinsi = rng.choice(["Jawa Barat", "DKI Jakarta", "Jawa Tengah", "Jawa Timur", "Banten"], n,
                      p=[0.4, 0.25, 0.12, 0.13, 0.1])
skor = 0.04 * (40 - usia) + 0.03 * frek + rng.normal(0, 0.6, n)
risiko = np.where(skor < 0.2, "Konservatif", np.where(skor < 1.0, "Moderat", "Agresif"))
pd.DataFrame({
    "kode_responden": [f"R{i:03d}" for i in range(1, n + 1)],          # EI
    "waktu_isi": pd.date_range("2026-11-01", periods=n, freq="37min").astype(str),  # NSA
    "usia": usia, "lama_investasi_bulan": lama, "frekuensi_transaksi_bulan": frek,
    "gender": gender, "pendidikan": pendidikan, "pekerjaan": pekerjaan, "provinsi": provinsi,
    "profil_risiko": risiko,                                           # SA
}).to_csv("data/contoh_primer.csv", index=False)
print("data/contoh_primer.csv dibuat (200 record sintetis).")
