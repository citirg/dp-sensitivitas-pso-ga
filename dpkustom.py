#!/usr/bin/env python3
"""
dpkustom.py -- Differential privacy sadar-sensitivitas dengan budget kustom.

Rekonstruksi untuk keperluan kuliah dari alur lima langkah pada:
  A. Majeed, C. Maple, S. O. Hwang, "A Sensitivity-Aware and PSO-Driven
  Differential Privacy Method With Customized Budgets for Structured Data
  Perturbation," IEEE TKDE, vol. 38, no. 5, 2026.

Langkah: (1) praproses, (2) clustering k-prototypes + elbow, (3) proximity
labelling dan partisi sensitivitas, (4) optimasi epsilon tiap partisi dengan
PSO standar dan GA standar, (5) penambahan noise (Laplace + eksponensial),
lalu evaluasi tujuh metrik.

Pemakaian:
  python dpkustom.py --config configs/contoh.json
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ranksums
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PARTISI = ["rho_l", "rho_m", "rho_h"]            # sensitivitas rendah, sedang, tinggi
LABEL = ["very close", "not very close", "far away"]
MAKS_KOMBINASI = 12000


# ----------------------------------------------------------------------------
# Langkah 1: praproses
# ----------------------------------------------------------------------------
class Data:
    """Dataset setelah praproses: hanya QID numerik, QID kategorikal, dan SA."""


def praproses(cfg):
    df = pd.read_csv(cfg["csv"], sep=cfg.get("sep", ","), skipinitialspace=True,
                     na_values=cfg.get("na_values", ["?"]))
    num, cat, sa = cfg["numeric_qid"], cfg["categorical_qid"], cfg["sa"]
    if not num or not cat:
        raise SystemExit("Dibutuhkan minimal satu QID numerik dan satu QID kategorikal.")
    buang = cfg.get("ei", []) + cfg.get("nsa", [])
    hilang = [c for c in num + cat + [sa] + buang if c not in df.columns]
    if hilang:
        raise SystemExit(f"Kolom tidak ditemukan di {cfg['csv']}: {hilang}\n"
                         f"Kolom yang ada: {list(df.columns)}")
    n_awal = len(df)
    df = df[num + cat + [sa]].dropna().reset_index(drop=True)   # hapus EI/NSA, susun ulang
    for c in cat + [sa]:
        df[c] = df[c].astype(str).str.strip()
    print(f"[1] Praproses: {n_awal} record -> {len(df)} record valid; "
          f"dihapus EI/NSA: {buang if buang else '-'}")

    d = Data()
    d.df, d.num, d.cat, d.sa = df, num, cat, sa
    X = df[num].astype(float).to_numpy()
    batas = cfg.get("numeric_bounds", {})
    d.lo = np.array([batas.get(c, [X[:, i].min()])[0] for i, c in enumerate(num)], float)
    d.hi = np.array([batas.get(c, [0, X[:, i].max()])[1] for i, c in enumerate(num)], float)
    tanpa = [c for c in num if c not in batas]
    if tanpa:
        print(f"    Catatan: batas {tanpa} diambil dari data (min/maks). Untuk jaminan DP "
              f"yang ketat, isi 'numeric_bounds' dari pengetahuan domain.")
    d.rentang = np.where(d.hi > d.lo, d.hi - d.lo, 1.0)
    d.Xn = np.clip((X - d.lo) / d.rentang, 0, 1)                 # numerik ternormalisasi [0,1]
    d.bulat = [bool(np.all(np.mod(X[:, i], 1) == 0)) for i in range(len(num))]
    d.kategori = [sorted(df[c].unique()) for c in cat]
    d.Xc = np.column_stack([pd.Categorical(df[c], categories=k).codes
                            for c, k in zip(cat, d.kategori)])
    d.kelas_sa = sorted(df[sa].unique())
    d.y = pd.Categorical(df[sa], categories=d.kelas_sa).codes
    d.n = len(df)
    return d


# ----------------------------------------------------------------------------
# Langkah 2: k-prototypes dan metode elbow
# ----------------------------------------------------------------------------
def jarak(Xn, Xc, cn, cc, gamma):
    """Ketidakmiripan k-prototypes: kuadrat selisih numerik + gamma * jumlah beda kategori."""
    return np.column_stack([((Xn - cn[j]) ** 2).sum(1) + gamma * (Xc != cc[j]).sum(1)
                            for j in range(len(cn))])


def kprototypes(Xn, Xc, k, gamma, rng, max_iter=50, tol=1e-4, n_init=3):
    terbaik = None
    for _ in range(n_init):
        idx = rng.choice(len(Xn), k, replace=False)
        cn, cc, biaya = Xn[idx].copy(), Xc[idx].copy(), np.inf
        for _ in range(max_iter):
            D = jarak(Xn, Xc, cn, cc, gamma)
            lab = D.argmin(1)
            for j in range(k):
                m = lab == j
                if not m.any():                                  # cluster kosong: inisialisasi ulang
                    r = rng.integers(len(Xn))
                    cn[j], cc[j] = Xn[r], Xc[r]
                    continue
                cn[j] = Xn[m].mean(0)                            # rata-rata untuk numerik
                cc[j] = [np.bincount(Xc[m, a]).argmax() for a in range(Xc.shape[1])]  # modus
            baru = D[np.arange(len(Xn)), lab].sum()
            if abs(biaya - baru) <= tol * max(baru, 1e-12):
                biaya = baru
                break
            biaya = baru
        D = jarak(Xn, Xc, cn, cc, gamma)
        lab = D.argmin(1)
        biaya = D[np.arange(len(Xn)), lab].sum()
        if terbaik is None or biaya < terbaik[0]:
            terbaik = (biaya, lab, D[np.arange(len(Xn)), lab])
    return terbaik


def elbow(d, gamma, rng, k_maks, out):
    """Biaya k-prototypes untuk k = 2..k_maks (pada sampel bila data besar) dan titik siku."""
    idx = rng.choice(d.n, min(d.n, 5000), replace=False)
    ks = list(range(2, k_maks + 1))
    biaya = [kprototypes(d.Xn[idx], d.Xc[idx], k, gamma, rng, n_init=2)[0] for k in ks]
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(biaya) - biaya[-1]) / max(biaya[0] - biaya[-1], 1e-12)
    siku = ks[int(np.argmax(1 - x - y))]                         # terjauh dari garis ujung-ke-ujung
    plt.figure(figsize=(5, 3.5))
    plt.plot(ks, biaya, "o-")
    plt.axvline(siku, ls="--", c="gray")
    plt.xlabel("Jumlah cluster k")
    plt.ylabel("Biaya k-prototypes")
    plt.title(f"Metode elbow (siku: k = {siku})")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "elbow.png"), dpi=150)
    plt.close()
    return siku


# ----------------------------------------------------------------------------
# Langkah 3: proximity labelling dan partisi sensitivitas
# ----------------------------------------------------------------------------
def partisi_sensitivitas(lab, dist, q=(0.33, 0.66)):
    """Tiap cluster: kuantil jarak ke pusat -> label -> partisi 0 (rho_l), 1 (rho_m), 2 (rho_h)."""
    part = np.zeros(len(lab), int)
    for j in np.unique(lab):
        m = lab == j
        d1, d2 = np.quantile(dist[m], q)
        part[m] = (dist[m] > d1).astype(int) + (dist[m] > d2).astype(int)
    return part


# ----------------------------------------------------------------------------
# Struktur kombinasi kategorikal untuk mekanisme eksponensial
# ----------------------------------------------------------------------------
def bangun_kombinasi(d):
    """
    Kombinasi = gabungan horizontal nilai semua QID kategorikal yang ada di T.
    Skor mekanisme eksponensial: u(x, r) = jumlah atribut yang sama antara
    kombinasi asli x dan kandidat r, sehingga 0 <= u <= |Xca| dan Delta_u = |Xca|.
    """
    d.kombinasi, d.kid = np.unique(d.Xc, axis=0, return_inverse=True)
    d.kid = d.kid.ravel()
    M, q = d.kombinasi.shape
    if M > MAKS_KOMBINASI:
        raise SystemExit(f"Jumlah kombinasi kategorikal {M} terlalu besar (> {MAKS_KOMBINASI}). "
                         f"Kurangi QID kategorikal atau gabungkan kategori yang jarang.")
    d.H = np.zeros((M, M), np.int8)                              # H[x, r] = u(x, r)
    for a in range(q):
        d.H += d.kombinasi[:, a][:, None] == d.kombinasi[:, a][None, :]
    d.ofs = np.concatenate([[0], np.cumsum([len(k) for k in d.kategori])])
    O = np.zeros((M, d.ofs[-1]), np.float32)                     # one-hot tiap kombinasi
    for a in range(q):
        O[np.arange(M), d.ofs[a] + d.kombinasi[:, a]] = 1
    # B[h, x, t] = banyaknya kandidat r dengan u(x, r) = h yang memuat kategori t
    d.B = np.stack([(d.H == h).astype(np.float32) @ O for h in range(q + 1)])
    d.Nh = d.B[:, :, :d.ofs[1]].sum(2)                           # banyaknya kandidat dengan u = h
    d.O = O


# ----------------------------------------------------------------------------
# Langkah 4: cost function (Pers. 13-18 pada paper)
# ----------------------------------------------------------------------------
def buat_cost(d, mask, jenis, skala_df):
    """
    Mengembalikan f(X) dengan X berukuran (P, 2) = (epsilon, alpha), tervektorisasi.
      rho_l: L_utility                    (Pers. 13 dan 16)
      rho_h: L_privacy = exp(eps) - 1     (Pers. 14 dan 17)
      rho_m: L_utility + L_privacy        (Pers. 15 dan 18)
    L_utility dihitung dalam bentuk tertutup (pendekatan):
      numerik    : E|rata-rata ber-noise - rata-rata asli| ~ 2b / sqrt(pi n),
                   b = skala_df * |Xnu| / (alpha * eps), pada skala ternormalisasi;
      kategorikal: |E[frekuensi ber-noise] - frekuensi asli| per kategori.
    """
    n, p, q = int(mask.sum()), d.Xn.shape[1], d.Xc.shape[1]
    idx, cacah = np.unique(d.kid[mask], return_counts=True)
    w = (cacah / n).astype(np.float32)
    Bp, Np = d.B[:, idx, :], d.Nh[:, idx]
    f_asli = w @ d.O[idx]
    h = np.arange(q + 1, dtype=np.float32)

    def utilitas(X):
        eps, alpha = X[:, 0], X[:, 1]
        b = skala_df * p / (alpha * eps)
        l_num = 2 * b / np.sqrt(np.pi * n)
        c = ((1 - alpha) * eps / (2 * q)).astype(np.float32)
        E = np.exp(c[:, None] * h[None, :])                      # (P, q+1)
        W = w[None, :] / (E @ Np)                                # (P, Mp)
        f_noise = np.einsum("ph,px,hxt->pt", E, W, Bp)
        selisih = np.abs(f_noise - f_asli[None, :])
        l_cat = np.mean([selisih[:, d.ofs[a]:d.ofs[a + 1]].mean(1) for a in range(q)], axis=0)
        return l_num + l_cat

    def privasi(X):
        return np.exp(X[:, 0]) - 1

    if jenis == "rho_l":
        return utilitas
    if jenis == "rho_h":
        return privasi
    return lambda X: utilitas(X) + privasi(X)


# ----------------------------------------------------------------------------
# Langkah 4: optimizer standar
# ----------------------------------------------------------------------------
def pso(f, lo, hi, pop, iters, rng, w=0.7298, c1=1.4962, c2=1.4962):
    """PSO standar (global-best, bobot inersia)."""
    X = rng.uniform(lo, hi, (pop, len(lo)))
    V = np.zeros_like(X)
    vmaks = 0.2 * (hi - lo)
    F = f(X)
    P, FP = X.copy(), F.copy()
    g = FP.argmin()
    kurva = [FP[g]]
    for _ in range(iters):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X), -vmaks, vmaks)
        X = np.clip(X + V, lo, hi)
        F = f(X)
        baik = F < FP
        P[baik], FP[baik] = X[baik], F[baik]
        g = FP.argmin()
        kurva.append(FP[g])
    return P[g], FP[g], np.array(kurva)


def ga(f, lo, hi, pop, iters, rng, pc=0.8, pm=0.1, turnamen=3, sigma=0.1):
    """GA standar berkode real: seleksi turnamen, crossover aritmetika, mutasi Gaussian, elitisme."""
    X = rng.uniform(lo, hi, (pop, len(lo)))
    F = f(X)
    kurva = [F.min()]
    for _ in range(iters):
        calon = rng.integers(pop, size=(pop, turnamen))
        menang = calon[np.arange(pop), F[calon].argmin(1)]
        P1, P2 = X[menang], X[rng.permutation(menang)]
        lam = rng.random((pop, 1))
        C = np.where(rng.random((pop, 1)) < pc, lam * P1 + (1 - lam) * P2, P1)
        mutasi = rng.random(C.shape) < pm
        C = np.clip(C + mutasi * rng.normal(0, sigma * (hi - lo), C.shape), lo, hi)
        FC = f(C)
        e, b = F.argmin(), FC.argmax()
        if F[e] < FC[b]:                                         # elitisme 1 individu
            C[b], FC[b] = X[e], F[e]
        X, F = C, FC
        kurva.append(F.min())
    g = F.argmin()
    return X[g], F[g], np.array(kurva)


OPTIMIZER = {"PSO": pso, "GA": ga}


def optimasi(d, part, cfg, out):
    lo = np.array([cfg["eps_min"], 0.1])
    hi = np.array([cfg["eps_max"], 0.9])
    baris, mentah, hasil = [], [], {}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    for pi, nama in enumerate(PARTISI):
        f = buat_cost(d, part == pi, nama, cfg["delta_f_scale"])
        akhir = {}
        for oi, (opt, fungsi) in enumerate(OPTIMIZER.items()):
            run, t0 = [], time.time()
            for r in range(cfg["runs"]):
                rng = np.random.default_rng([cfg["seed"], pi, oi, r])
                x, fx, kurva = fungsi(f, lo, hi, cfg["pop"], cfg["iters"], rng)
                run.append((fx, x, kurva))
                mentah.append(dict(partisi=nama, optimizer=opt, run=r + 1, cost=fx,
                                   eps=x[0], alpha=x[1]))
            detik = (time.time() - t0) / cfg["runs"]
            F = np.array([r[0] for r in run])
            xb = run[int(F.argmin())][1]
            akhir[opt] = F
            hasil[(opt, nama)] = (float(xb[0]), float(xb[1]) if nama != "rho_h"
                                  else cfg["alpha_rho_h"])
            baris.append({"Partisi": nama, "Optimizer": opt, "eps*": xb[0],
                          "alpha*": xb[1] if nama != "rho_h" else np.nan,
                          "Terbaik": F.min(), "Terburuk": F.max(), "Rata-rata": F.mean(),
                          "Simp. baku": F.std(ddof=1) if len(F) > 1 else 0.0,
                          "Waktu/run (s)": detik})
            ax[pi].plot(np.mean([r[2] for r in run], axis=0), label=opt)
        p = 1.0 if np.allclose(akhir["PSO"], akhir["GA"]) else ranksums(akhir["PSO"], akhir["GA"]).pvalue
        for b in baris[-2:]:
            b["p-value"] = p
        ax[pi].set_title(f"Konvergensi rata-rata, {nama}")
        ax[pi].set_xlabel("Iterasi / generasi")
        ax[pi].set_ylabel("Cost")
        ax[pi].legend()
        print(f"    {nama}: PSO eps*={hasil[('PSO', nama)][0]:.4f}, "
              f"GA eps*={hasil[('GA', nama)][0]:.4f}, p-value={p:.3g}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "konvergensi.png"), dpi=150)
    plt.close(fig)
    pd.DataFrame(mentah).to_csv(os.path.join(out, "optimasi_semua_run.csv"), index=False)
    return pd.DataFrame(baris), hasil


# ----------------------------------------------------------------------------
# Langkah 5: penambahan noise
# ----------------------------------------------------------------------------
def tambah_noise(d, part, eps, alpha, skala_df, rng):
    """
    eps[i], alpha[i] untuk partisi i. Budget tiap record: eps_nu = alpha*eps dibagi rata
    ke |Xnu| atribut (mekanisme Laplace), eps_ca = (1-alpha)*eps untuk satu kali
    mekanisme eksponensial pada kombinasi kategorikal. Hasil numerik dipotong ke batas
    (post-processing, tidak mengubah jaminan DP).
    """
    p, q = d.Xn.shape[1], d.Xc.shape[1]
    Tn, Tk = d.Xn.copy(), d.kid.copy()
    for i in np.unique(part):
        m = np.flatnonzero(part == i)
        b = skala_df * p / (alpha[i] * eps[i])
        Tn[m] = np.clip(d.Xn[m] + rng.laplace(0, b, (len(m), p)), 0, 1)
        c = (1 - alpha[i]) * eps[i] / (2 * q)
        for x in np.unique(d.kid[m]):
            baris = m[d.kid[m] == x]
            pr = np.exp(c * d.H[x].astype(float))
            Tk[baris] = rng.choice(len(pr), len(baris), p=pr / pr.sum())
    return Tn, Tk


def ke_dataframe(d, Tn, Tk):
    X = d.lo + Tn * d.rentang
    out = {}
    for i, c in enumerate(d.num):
        out[c] = np.rint(X[:, i]).astype(int) if d.bulat[i] else np.round(X[:, i], 4)
    for a, c in enumerate(d.cat):
        out[c] = np.array(d.kategori[a])[d.kombinasi[Tk, a]]
    out[d.sa] = d.df[d.sa].to_numpy()                            # SA dirilis tanpa perubahan
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Evaluasi: tujuh metrik (Pers. 20-26 pada paper)
# ----------------------------------------------------------------------------
def fitur(d, Tn, Tk):
    return np.hstack([Tn, d.O[Tk]])


def galat_relatif(a, b):
    return abs(a - b) / abs(a) if a != 0 else None


def evaluasi(d, Tn, Tk, seed, asli=False):
    Tc = d.kombinasi[Tk]
    y = d.y
    hasil = {}
    if not asli:
        hasil["MAE"] = np.abs(Tn - d.Xn).mean()                  # pada skala ternormalisasi
        hasil["TVD"] = np.mean([0.5 * np.abs(np.bincount(Tc[:, a], minlength=len(k)) -
                                             np.bincount(d.Xc[:, a], minlength=len(k))).sum() / d.n
                                for a, k in enumerate(d.kategori)])
        qn, qc, qm = [], [], []
        med = np.median(d.Xn, axis=0)
        for i in range(d.Xn.shape[1]):
            qn.append(galat_relatif(d.Xn[:, i].mean() * d.rentang[i] + d.lo[i],
                                    Tn[:, i].mean() * d.rentang[i] + d.lo[i]))
            qn.append(galat_relatif((d.Xn[:, i] <= med[i]).sum(), (Tn[:, i] <= med[i]).sum()))
        for a in range(d.Xc.shape[1]):
            cacah = np.bincount(d.Xc[:, a])
            for t in (cacah.argmax(), cacah.argmin()):
                qc.append(galat_relatif((d.Xc[:, a] == t).sum(), (Tc[:, a] == t).sum()))
            t = cacah.argmax()
            qm.append(galat_relatif(((d.Xc[:, a] == t) & (d.Xn[:, 0] <= med[0])).sum(),
                                    ((Tc[:, a] == t) & (Tn[:, 0] <= med[0])).sum()))
        rata = lambda v: float(np.mean([e for e in v if e is not None]))
        hasil["QE_num"], hasil["QE_cat"], hasil["QE_mix"] = rata(qn), rata(qc), rata(qm)
        hasil["QErate"] = rata(qn + qc + qm)
    # CErate: SVM linear dilatih pada T_P, diuji pada data asli yang tidak dipakai melatih
    latih, uji = train_test_split(np.arange(d.n), test_size=0.3, random_state=seed,
                                  stratify=y if np.bincount(y).min() > 1 else None)
    svm = LinearSVC(C=1.0, max_iter=5000, random_state=seed).fit(fitur(d, Tn, Tk)[latih], y[latih])
    hasil["CErate"] = 1 - (svm.predict(fitur(d, d.Xn, d.kid)[uji]) == y[uji]).mean()
    # SADR: penyerang tahu kombinasi QID kategorikal target, lalu melihat SA pada grup itu di T_P
    K = np.zeros((len(d.kombinasi), len(d.kelas_sa)))
    np.add.at(K, (Tk, y), 1)
    total = K[d.kid].sum(1)
    umum = np.bincount(y, minlength=len(d.kelas_sa)) / d.n
    hasil["SADR"] = np.where(total > 0, K[d.kid, y] / np.maximum(total, 1), umum[y]).mean()
    # AA: penyerang melatih model pada T_P, lalu menebak SA dari QID asli target
    pohon = DecisionTreeClassifier(max_depth=8, random_state=seed).fit(fitur(d, Tn, Tk), y)
    hasil["AA"] = (pohon.predict(fitur(d, d.Xn, d.kid)) == y).mean()
    # DRC: bagian nilai QID kategorikal yang tepat sama dengan nilai asli
    hasil["DRC"] = (Tc == d.Xc).mean()
    return hasil


# ----------------------------------------------------------------------------
# Keluaran
# ----------------------------------------------------------------------------
def tabel_md(df, digit=4):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "---" if np.isnan(v) else f"{v:.{digit}g}"
        return str(v)
    baris = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    baris += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(baris)


def jalankan(cfg):
    out = os.path.join(cfg["out_dir"], cfg["name"])
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    t_mulai = time.time()

    d = praproses(cfg)
    if d.n < 30:
        raise SystemExit("Data terlalu sedikit (< 30 record).")

    gamma = cfg["gamma"] if cfg.get("gamma") else 0.5 * d.Xn.std(0).mean()
    k_siku = elbow(d, gamma, rng, min(cfg["k_max"], d.n // 10), out)
    k = cfg["k"] if cfg.get("k") else k_siku
    _, lab, dist = kprototypes(d.Xn, d.Xc, k, gamma, rng)
    print(f"[2] k-prototypes: siku elbow k={k_siku}, dipakai k={k}, gamma={gamma:.4f}")

    part = partisi_sensitivitas(lab, dist)
    ukuran = np.bincount(part, minlength=3)
    print(f"[3] Partisi sensitivitas: rho_l={ukuran[0]}, rho_m={ukuran[1]}, rho_h={ukuran[2]}")
    pd.DataFrame({"cluster": lab, "jarak": dist, "label": np.array(LABEL)[part],
                  "partisi": np.array(PARTISI)[part]}).to_csv(os.path.join(out, "partisi.csv"),
                                                            index_label="record")

    bangun_kombinasi(d)
    print(f"[4] Optimasi epsilon: {len(d.kombinasi)} kombinasi kategorikal, "
          f"{cfg['runs']} run x {cfg['pop']} individu x {cfg['iters']} iterasi")
    tab_opt, eps_opt = optimasi(d, part, cfg, out)
    tab_opt.to_csv(os.path.join(out, "optimasi.csv"), index=False)

    print("[5] Penambahan noise dan evaluasi")
    satu = np.zeros(d.n, int)
    metode = {f"Fixed-eps={e:g}": (satu, [e], [0.5]) for e in cfg["fixed_eps"]}
    for opt in OPTIMIZER:
        metode[f"{opt}-DP"] = (part, [eps_opt[(opt, n)][0] for n in PARTISI],
                               [eps_opt[(opt, n)][1] for n in PARTISI])
    baris = [{"Metode": "Tanpa noise (T)", **evaluasi(d, d.Xn, d.kid, cfg["seed"], asli=True)}]
    for nama, (pt, eps, alpha) in metode.items():
        ulang = []
        for u in range(cfg["noise_reps"]):                       # metrik dirata-rata atas beberapa noise
            Tn, Tk = tambah_noise(d, pt, eps, alpha, cfg["delta_f_scale"], rng)
            if u == 0:
                ke_dataframe(d, Tn, Tk).to_csv(
                    os.path.join(out, f"TP_{nama.replace('=', '_')}.csv"), index=False)
            ulang.append(evaluasi(d, Tn, Tk, cfg["seed"]))
        baris.append({"Metode": nama, **pd.DataFrame(ulang).mean().to_dict()})
    kolom = ["Metode", "MAE", "TVD", "CErate", "QErate", "QE_num", "QE_cat", "QE_mix",
             "SADR", "AA", "DRC"]
    tab_met = pd.DataFrame(baris)[kolom]
    tab_met.to_csv(os.path.join(out, "metrik.csv"), index=False)

    urut = {opt: eps_opt[(opt, "rho_h")][0] < eps_opt[(opt, "rho_m")][0] < eps_opt[(opt, "rho_l")][0]
            for opt in OPTIMIZER}
    with open(os.path.join(out, "ringkasan.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Ringkasan: {cfg['name']}\n\n"
                 f"- Record valid: {d.n}; QID numerik: {d.num}; QID kategorikal: {d.cat}; SA: {d.sa}\n"
                 f"- k (siku elbow): {k_siku}; k dipakai: {k}; gamma: {gamma:.4f}\n"
                 f"- Ukuran partisi: rho_l={ukuran[0]}, rho_m={ukuran[1]}, rho_h={ukuran[2]}\n"
                 f"- Rentang pencarian: eps in [{cfg['eps_min']}, {cfg['eps_max']}], alpha in [0.1, 0.9]\n"
                 f"- Run: {cfg['runs']}; populasi: {cfg['pop']}; iterasi: {cfg['iters']}; seed: {cfg['seed']}\n"
                 f"- eps_rho_h < eps_rho_m < eps_rho_l: "
                 + ", ".join(f"{o}: {'ya' if v else 'tidak'}" for o, v in urut.items()) + "\n\n"
                 "## Hasil optimasi\n\n" + tabel_md(tab_opt) + "\n\n"
                 "## Metrik utilitas dan privasi\n\n" + tabel_md(tab_met) + "\n\n"
                 "MAE pada skala ternormalisasi [0,1]. MAE, TVD, CErate, QErate: makin kecil "
                 "makin baik (utilitas). SADR, AA, DRC: makin kecil makin baik (privasi). "
                 f"Metrik dirata-rata atas {cfg['noise_reps']} kali penambahan noise.\n")
    print(tab_met.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Selesai dalam {time.time() - t_mulai:.1f} s. Hasil ada di {out}/")


BAWAAN = dict(sep=",", k=None, k_max=10, gamma=None, eps_min=0.01, eps_max=1.0,
              alpha_rho_h=0.5, delta_f_scale=1.0, fixed_eps=[0.01, 0.1, 1.0],
              runs=30, pop=20, iters=50, noise_reps=5, seed=1, out_dir="hasil", ei=[], nsa=[])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True, help="berkas konfigurasi JSON dataset")
    for nama in ("runs", "pop", "iters", "seed", "k"):
        ap.add_argument(f"--{nama}", type=int, help=f"menimpa '{nama}' pada konfigurasi")
    arg = ap.parse_args()
    with open(arg.config, encoding="utf-8") as fh:
        cfg = {**BAWAAN, **json.load(fh)}
    cfg.update({k: v for k, v in vars(arg).items() if k != "config" and v is not None})
    jalankan(cfg)
