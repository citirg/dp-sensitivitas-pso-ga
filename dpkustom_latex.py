#!/usr/bin/env python3
"""
dpkustom_latex.py -- menjalankan dpkustom.py sekaligus membuat gambar LaTeX standalone.

Pemakaian (opsi sama dengan dpkustom.py):
  python dpkustom_latex.py --config configs/primer.json

Selain semua keluaran dpkustom.py, folder hasil/<nama>/ akan berisi:
  gambar_elbow.tex        grafik metode elbow (pgfplots, \\documentclass{standalone})
  gambar_konvergensi.tex  kurva konvergensi rata-rata PSO dan GA tiap partisi
Unggah kedua berkas itu ke proyek Overleaf, lalu panggil dengan \\includestandalone.
"""
import argparse
import json
import os

import numpy as np

import dpkustom as dk

elbow_data, kurva = [], {}
_kprototypes = dk.kprototypes


def _rekam_elbow(Xn, Xc, k, gamma, rng, **kw):
    hasil = _kprototypes(Xn, Xc, k, gamma, rng, **kw)
    if kw.get("n_init") == 2:                                    # hanya panggilan dari elbow()
        elbow_data.append((k, hasil[0]))
    return hasil


def _rekam_kurva(nama, fungsi):
    def bungkus(*a, **kw):
        x, fx, k = fungsi(*a, **kw)
        kurva.setdefault(nama, []).append(k)
        return x, fx, k
    return bungkus


dk.kprototypes = _rekam_elbow
dk.OPTIMIZER = {nama: _rekam_kurva(nama, f) for nama, f in dk.OPTIMIZER.items()}

KEPALA = ("\\documentclass[border=2pt]{standalone}\n\\usepackage{pgfplots}\n"
          "\\usepgfplotslibrary{groupplots}\n\\pgfplotsset{compat=1.17}\n"
          "\\begin{document}\n\\begin{tikzpicture}\n")
KAKI = "\\end{tikzpicture}\n\\end{document}\n"


def koordinat(xs, ys):
    return " ".join(f"({x},{y:.5g})" for x, y in zip(xs, ys))


def tulis_gambar(out, runs):
    with open(os.path.join(out, "gambar_elbow.tex"), "w", encoding="utf-8") as fh:
        ks, biaya = zip(*elbow_data)
        fh.write(KEPALA + "\\begin{axis}[width=8cm, height=5.5cm, grid=major,\n"
                 "  xlabel={Jumlah cluster $k$}, ylabel={Biaya $k$-prototypes}]\n"
                 f"\\addplot[blue, mark=*] coordinates {{{koordinat(ks, biaya)}}};\n"
                 "\\end{axis}\n" + KAKI)
    with open(os.path.join(out, "gambar_konvergensi.tex"), "w", encoding="utf-8") as fh:
        fh.write(KEPALA + "\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.5cm},\n"
                 "  width=5.6cm, height=4.6cm, grid=major, xlabel={Iterasi},\n"
                 "  legend style={font=\\footnotesize}, title style={font=\\small}]\n")
        for pi, nama in enumerate(["\\rho_l", "\\rho_m", "\\rho_h"]):
            fh.write("\\nextgroupplot[title={$" + nama + "$}" + (", ylabel={Cost}" if pi == 0 else "") + "]\n")
            for opt, gaya in (("PSO", "blue, thick"), ("GA", "red, thick, dashed")):
                rata = np.mean(kurva[opt][pi * runs:(pi + 1) * runs], axis=0)
                fh.write(f"\\addplot[{gaya}] coordinates {{{koordinat(range(len(rata)), rata)}}};\n")
            if pi == 0:
                fh.write("\\legend{PSO, GA}\n")
        fh.write("\\end{groupplot}\n" + KAKI)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True, help="berkas konfigurasi JSON dataset")
    for nama in ("runs", "pop", "iters", "seed", "k"):
        ap.add_argument(f"--{nama}", type=int, help=f"menimpa '{nama}' pada konfigurasi")
    arg = ap.parse_args()
    with open(arg.config, encoding="utf-8") as fh:
        cfg = {**dk.BAWAAN, **json.load(fh)}
    cfg.update({k: v for k, v in vars(arg).items() if k != "config" and v is not None})
    dk.jalankan(cfg)
    out = os.path.join(cfg["out_dir"], cfg["name"])
    tulis_gambar(out, cfg["runs"])
    print(f"Gambar LaTeX: {out}/gambar_elbow.tex dan {out}/gambar_konvergensi.tex")
