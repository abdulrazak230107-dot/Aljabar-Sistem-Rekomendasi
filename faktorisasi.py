"""
faktorisasi.py
Implementasi Matrix Factorization (low-rank approximation) dengan
Stochastic Gradient Descent untuk memprediksi skor preferensi
pengguna terhadap konten yang belum pernah ia akses.

Model: R[u,i] ~ P[u,:] . Q[i,:]^T + bu[u] + bi[i] + mu
"""

import numpy as np


def buildMatriksRiwayat(rows, n_user, n_item):
    """Mengubah data riwayat (list of tuple) menjadi matriks R
    berukuran n_user x n_item beserta mask entri yang teramati."""
    R = np.zeros((n_user, n_item))
    mask = np.zeros((n_user, n_item), dtype=bool)
    for u, i, _, _, skor in rows:
        R[u, i] = skor
        mask[u, i] = True
    return R, mask


def trainFaktorisasi(R, mask, k=8, lr=0.01, reg=0.05, epoch=200, verbose=False):
    """Melatih matriks faktor P (user) dan Q (item) menggunakan SGD
    untuk meminimalkan fungsi objektif:
        J = sum((r_ui - pred)^2) + reg * (||P||^2 + ||Q||^2 + b_u^2 + b_i^2)
    """
    n_user, n_item = R.shape
    rng = np.random.default_rng(13523073)
    P = rng.normal(0, 0.1, (n_user, k))
    Q = rng.normal(0, 0.1, (n_item, k))
    bu = np.zeros(n_user)
    bi = np.zeros(n_item)
    mu = R[mask].mean()

    observed = np.argwhere(mask)
    riwayatRMSE = []

    for ep in range(epoch):
        rng.shuffle(observed)
        for u, i in observed:
            pred = mu + bu[u] + bi[i] + P[u, :] @ Q[i, :]
            err = R[u, i] - pred

            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            Pu_old = P[u, :].copy()
            P[u, :] += lr * (err * Q[i, :] - reg * P[u, :])
            Q[i, :] += lr * (err * Pu_old - reg * Q[i, :])

        pred_all = mu + bu[:, None] + bi[None, :] + P @ Q.T
        rmse_ep = np.sqrt(np.mean((R[mask] - pred_all[mask]) ** 2))
        riwayatRMSE.append(rmse_ep)
        if verbose and (ep + 1) % 20 == 0:
            print(f"Epoch {ep+1:3d}/{epoch} - RMSE training: {rmse_ep:.4f}")

    model = {"P": P, "Q": Q, "bu": bu, "bi": bi, "mu": mu}
    return model, riwayatRMSE


def prediksiMatriks(model):
    """Mengembalikan matriks prediksi skor untuk seluruh pasangan user-item."""
    P, Q, bu, bi, mu = model["P"], model["Q"], model["bu"], model["bi"], model["mu"]
    pred = mu + bu[:, None] + bi[None, :] + P @ Q.T
    return np.clip(pred, 1, 5)


def hitungRMSE(R, mask, pred):
    return float(np.sqrt(np.mean((R[mask] - pred[mask]) ** 2)))


def rekomendasiUntukUser(user_id, pred, mask_riwayat, item_names, item_platform, top_n=5, platform=None):
    """Mengembalikan top_n item dengan skor prediksi tertinggi
    untuk seorang user, dikecualikan item yang sudah ada di riwayatnya.
    Bisa difilter berdasarkan platform ('Netflix' / 'Spotify')."""
    skor_user = pred[user_id, :].copy()
    sudahDiakses = mask_riwayat[user_id, :]
    kandidat = []
    for i in range(len(item_names)):
        if sudahDiakses[i]:
            continue
        if platform is not None and item_platform[i] != platform:
            continue
        kandidat.append((item_names[i], item_platform[i], skor_user[i]))
    kandidat.sort(key=lambda x: x[2], reverse=True)
    return kandidat[:top_n]
