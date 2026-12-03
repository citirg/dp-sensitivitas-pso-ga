#!/usr/bin/env python3
"""
Mengunduh tiga dataset sekunder publik yang dipakai paper rujukan ke folder data/:
  adult.csv, bank.csv, compas.csv
Kolom 'sex' diganti namanya menjadi 'gender'.
"""
import io
import os
import urllib.request
import zipfile

import pandas as pd

ADULT = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
BANK = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
COMPAS = ("https://raw.githubusercontent.com/propublica/compas-analysis/"
          "master/compas-scores-two-years.csv")


def ambil(url):
    print("Mengunduh", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def adult():
    kolom = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
             "occupation", "relationship", "race", "gender", "capital_gain", "capital_loss",
             "hours_per_week", "native_country", "income"]
    df = pd.read_csv(io.BytesIO(ambil(ADULT)), names=kolom, skipinitialspace=True)
    df.to_csv("data/adult.csv", index=False)
    print("  data/adult.csv:", df.shape)


def bank():
    luar = zipfile.ZipFile(io.BytesIO(ambil(BANK)))
    dalam = zipfile.ZipFile(io.BytesIO(luar.read("bank.zip")))
    df = pd.read_csv(io.BytesIO(dalam.read("bank-full.csv")), sep=";")
    df.to_csv("data/bank.csv", index=False)
    print("  data/bank.csv:", df.shape)


def compas():
    df = pd.read_csv(io.BytesIO(ambil(COMPAS))).rename(columns={"sex": "gender"})
    df["two_year_recid"] = df["two_year_recid"].map({0: "tidak", 1: "ya"})
    df.to_csv("data/compas.csv", index=False)
    print("  data/compas.csv:", df.shape)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for f in (adult, bank, compas):
        try:
            f()
        except Exception as e:                                   # noqa: BLE001
            print(f"  GAGAL ({f.__name__}): {e}\n  Unduh manual, lihat README.")
