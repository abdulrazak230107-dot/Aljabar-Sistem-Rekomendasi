"""
data_loader.py
Membentuk dataset sintetis riwayat preferensi pengguna terhadap
konten Netflix (film) dan Spotify (lagu), lalu menyimpannya ke data.csv
dalam format: user_id,item_id,platform,skor

Skor (1-5) merepresentasikan hasil normalisasi dari intensitas
riwayat (durasi tonton / jumlah putar ulang) seorang pengguna
terhadap suatu konten.
"""

import numpy as np

np.random.seed(13523073)

N_USER = 40
N_MOVIE = 25   # konten Netflix
N_SONG = 25    # konten Spotify
N_ITEM = N_MOVIE + N_SONG
K_TRUE = 4     # dimensi laten "asli" yang membangun data (tidak diketahui sistem)
SPARSITY = 0.30  # proporsi entri matriks yang "teramati" (ada riwayat)

MOVIE_TITLES = [f"Film{str(i+1).zfill(2)}" for i in range(N_MOVIE)]
SONG_TITLES = [f"Lagu{str(i+1).zfill(2)}" for i in range(N_SONG)]
ITEM_NAMES = MOVIE_TITLES + SONG_TITLES
ITEM_PLATFORM = ["Netflix"] * N_MOVIE + ["Spotify"] * N_SONG


def generate_ground_truth():
    # vektor laten pengguna & item "sebenarnya" untuk mensimulasikan
    # preferensi konsisten (mis. pengguna yang suka genre tertentu)
    U_true = np.random.normal(0, 1, (N_USER, K_TRUE))
    V_true = np.random.normal(0, 1, (N_ITEM, K_TRUE))
    raw = U_true @ V_true.T
    # skala ke rentang 1-5
    raw = (raw - raw.min()) / (raw.max() - raw.min())
    R_full = 1 + raw * 4
    return R_full


def build_dataset():
    R_full = generate_ground_truth()
    mask = np.random.rand(N_USER, N_ITEM) < SPARSITY
    # pastikan tiap user punya minimal 3 riwayat & tiap item minimal 2 riwayat
    for u in range(N_USER):
        if mask[u].sum() < 3:
            idx = np.random.choice(N_ITEM, 3, replace=False)
            mask[u, idx] = True
    for i in range(N_ITEM):
        if mask[:, i].sum() < 2:
            idx = np.random.choice(N_USER, 2, replace=False)
            mask[idx, i] = True

    rows = []
    for u in range(N_USER):
        for i in range(N_ITEM):
            if mask[u, i]:
                noise = np.random.normal(0, 0.15)
                skor = np.clip(R_full[u, i] + noise, 1, 5)
                rows.append((u, i, ITEM_PLATFORM[i], round(float(skor), 2)))
    return rows, R_full, mask


def save_csv(rows, path="data.csv"):
    with open(path, "w") as f:
        f.write("user_id,item_id,item_name,platform,skor\n")
        for u, i, plat, skor in rows:
            f.write(f"{u},{i},{ITEM_NAMES[i]},{plat},{skor}\n")


if __name__ == "__main__":
    rows, R_full, mask = build_dataset()
    save_csv(rows)
    print(f"Jumlah pengguna       : {N_USER}")
    print(f"Jumlah konten Netflix : {N_MOVIE}")
    print(f"Jumlah konten Spotify : {N_SONG}")
    print(f"Total entri riwayat   : {len(rows)}")
    print(f"Kepadatan matriks     : {len(rows) / (N_USER * N_ITEM) * 100:.2f}%")
