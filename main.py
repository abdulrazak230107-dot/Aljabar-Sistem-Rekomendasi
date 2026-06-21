"""
main.py
Simulasi sistem prediksi preferensi konten berbasis faktorisasi
matriks untuk riwayat pengguna Netflix & Spotify.
"""

import time
import numpy as np
from faktorisasi import (
    buildMatriksRiwayat, trainFaktorisasi, prediksiMatriks,
    hitungRMSE, rekomendasiUntukUser
)

N_USER = 40
N_MOVIE = 25
N_SONG = 25
N_ITEM = N_MOVIE + N_SONG


def loadCSV(path="data.csv"):
    rows = []
    item_names = [None] * N_ITEM
    item_platform = [None] * N_ITEM
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            u, i, nama, plat, skor = line.strip().split(",")
            u, i, skor = int(u), int(i), float(skor)
            rows.append((u, i, nama, plat, skor))
            item_names[i] = nama
            item_platform[i] = plat
    return rows, item_names, item_platform


def splitTrainTest(rows, test_ratio=0.2, seed=13523073):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    rng.shuffle(idx)
    n_test = int(len(rows) * test_ratio)
    test_idx = set(idx[:n_test].tolist())
    train_rows, test_rows = [], []
    for j, r in enumerate(rows):
        (test_rows if j in test_idx else train_rows).append(r)
    return train_rows, test_rows


if __name__ == "__main__":
    rows, item_names, item_platform = loadCSV("data.csv")
    train_rows, test_rows = splitTrainTest(rows)

    R_train, mask_train = buildMatriksRiwayat(train_rows, N_USER, N_ITEM)
    R_test, mask_test = buildMatriksRiwayat(test_rows, N_USER, N_ITEM)

    print(f"Total riwayat        : {len(rows)}")
    print(f"Data latih / uji     : {len(train_rows)} / {len(test_rows)}")

    startTime = time.time()
    model, riwayatRMSE = trainFaktorisasi(
        R_train, mask_train, k=8, lr=0.01, reg=0.05, epoch=200, verbose=True
    )
    elapsed = time.time() - startTime
    print(f"\nMatriks faktor selesai dilatih dalam {elapsed:.2f} detik.")

    pred = prediksiMatriks(model)
    rmse_train = hitungRMSE(R_train, mask_train, pred)
    rmse_test = hitungRMSE(R_test, mask_test, pred)
    print(f"RMSE data latih : {rmse_train:.4f}")
    print(f"RMSE data uji   : {rmse_test:.4f}")

    np.save("riwayat_rmse.npy", np.array(riwayatRMSE))
    np.save("pred_matrix.npy", pred)
    np.save("mask_train.npy", mask_train)
    np.save("R_train.npy", R_train)

    # ---- Studi kasus 1: rekomendasi untuk pengguna dengan riwayat cukup ----
    uji_user = 3
    print(f"\n=== Rekomendasi untuk Pengguna {uji_user} ===")
    riwayat_user = [(item_names[i], item_platform[i], R_train[uji_user, i])
                     for i in range(N_ITEM) if mask_train[uji_user, i]]
    print(f"Jumlah riwayat pengguna {uji_user}: {len(riwayat_user)}")
    for nama, plat, skor in sorted(riwayat_user, key=lambda x: -x[2])[:5]:
        print(f"  (riwayat) {nama:8s} [{plat:7s}] skor={skor:.2f}")

    top5 = rekomendasiUntukUser(uji_user, pred, mask_train, item_names, item_platform, top_n=5)
    for nama, plat, skor in top5:
        print(f"  (rekomendasi) {nama:8s} [{plat:7s}] prediksi={skor:.4f}")

    # ---- Studi kasus 2: cold-start, pengguna dengan riwayat sangat sedikit ----
    print("\n=== Studi Kasus Cold-Start (riwayat disisakan 1 entri) ===")
    cold_user = 10
    asli_count = mask_train[cold_user, :].sum()
    mask_cold = mask_train.copy()
    R_cold = R_train.copy()
    idx_terisi = np.where(mask_cold[cold_user, :])[0]
    sisakan = idx_terisi[:1]
    hapus = idx_terisi[1:]
    mask_cold[cold_user, hapus] = False
    R_cold[cold_user, hapus] = 0
    model_cold, _ = trainFaktorisasi(R_cold, mask_cold, k=8, lr=0.01, reg=0.05, epoch=200)
    pred_cold = prediksiMatriks(model_cold)
    rmse_cold_user = np.sqrt(np.mean((R_train[cold_user, mask_train[cold_user]] -
                                       pred_cold[cold_user, mask_train[cold_user]]) ** 2))
    print(f"Riwayat asli pengguna {cold_user}: {asli_count} -> disisakan: {len(sisakan)}")
    print(f"RMSE prediksi vs riwayat asli (cold-start): {rmse_cold_user:.4f}")

    # ---- Studi kasus 3: item id tidak valid ----
    print("\n=== Studi Kasus Input Tidak Valid ===")
    try:
        idx_invalid = 999
        _ = item_names[idx_invalid]
    except IndexError:
        print(f"PERINGATAN: item_id 999 tidak ditemukan dalam dataset (total item = {N_ITEM}).")

    # ---- Studi kasus 4: user id kosong ----
    print("\n=== Studi Kasus Input Kosong ===")
    masukan = ""
    if masukan.strip() == "":
        print("Input tidak boleh kosong.")
