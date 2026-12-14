# Catatan Diskusi: Data Duplikat (Hotel Booking Demand)

Catatan ini disimpan untuk analisis pembanding setelah notebook utama selesai.
**Keputusan sementara: baris duplikat dihapus** (`drop_duplicates()` pada seluruh kolom).

## 1. Temuan dari data

| Temuan | Angka |
|---|---|
| Baris duplikat | 31.994 baris (26,8% dari 119.390) |
| Cancellation rate data mentah | sekitar 37% |
| Cancellation rate setelah duplikat dihapus | **27,5%** (87.396 baris) |
| Cancellation rate pada baris duplikat | **63,1%** |
| Cancellation rate pada baris unik | 27,5% |
| Porsi pembatalan yang berada di baris duplikat | sekitar 46% (perhitungan: 31.994 x 63,1% = 20.200 dari total 44.224 pembatalan) |
| Segmen pada baris duplikat | Groups 46,5%, Offline TA/TO 32,3%, Online TA 15,2%, Corporate 3,4%, Direct 2,5% |
| Agen terbanyak pada baris duplikat | agen 1 (5.959), 9 (3.202), 6 (2.173), 37 (1.005), 3 (973) |

## 2. Pengamatan manual

- Banyak baris duplikat memiliki **indeks yang berdekatan** pada file.
- `previous_cancellations` dan `previous_bookings_not_canceled` identik, termasuk beberapa yang bukan nol (sebagian besar 0).
- Tanggal pembatalan (`reservation_status_date`) identik. Pada reservasi non-group, booking dan pembatalan di hari yang sama terasa janggal.
- Sebagian duplikat terlihat normal, sehingga **penghapusan selektif tidak mungkin**.

Kesimpulan: baris duplikat kemungkinan **bukan observasi independen**, melainkan satu transaksi yang tercatat beberapa kali.

## 3. Dua hipotesis penyebab (belum terbukti)

1. **Reservasi dengan banyak kamar** (sah): rombongan atau agen memesan beberapa kamar dengan atribut sama, lalu membatalkannya bersamaan.
2. **Artefak ekstraksi**: paper sumber menggabungkan tabel *booking* dan *change log*, yang bisa menghasilkan baris ganda.

Pengecekan untuk membedakannya:

```python
copies = df.groupby(list(df.columns), dropna=False).size()
copies = copies[copies > 1]
print(copies.value_counts().sort_index().head(15))
```

- Jumlah salinan beragam (2, 3, 5, 10, ...) dan terkonsentrasi di Groups / Offline TA/TO: condong ke hipotesis 1.
- Hampir semuanya tepat 2 salinan dan tersebar di banyak segmen: condong ke hipotesis 2.

Periksa juga `deposit_type` pada baris duplikat, karena mungkin terkait dengan pola `Non Refund` yang janggal.

## 4. Opsi penanganan yang dibahas

| Opsi | Cara | Kelebihan | Kekurangan |
|---|---|---|---|
| **A. Hapus (dipakai sementara)** | `drop_duplicates()` | Sederhana. Satu baris per reservasi. Skor tidak digelembungkan | Membuang sekitar 46% pembatalan. Cancellation rate dan *revenue at risk* bisa terlihat lebih kecil |
| B. Pertahankan, split berbasis grup | `GroupShuffleSplit` / `StratifiedGroupKFold` dengan hash baris | Tidak ada baris identik di dua sisi, tanpa buang data | Baris tetap tidak independen. Satu rombongan besar bisa mendominasi metrik |
| C. Hapus, tambah `n_rooms` dan `weight` | Lihat kode di bawah | Informasi ukuran blok tidak hilang | `n_rooms` kemungkinan **tidak tersedia di produksi**, dan bisa mempelajari artefak dataset |

Catatan tentang `is_duplicate`: jika duplikat dihapus, fitur ini konstan (semua `False`) sehingga tidak berguna.

Opsi C (referensi):

```python
excl = ['is_canceled', 'reservation_status', 'reservation_status_date', 'assigned_room_type']
feat_cols = [c for c in df.columns if c not in excl]
df['n_rooms'] = df.groupby(feat_cols, dropna=False)['hotel'].transform('size')   # tanpa kolom hasil akhir, agar tidak bocor label
all_cols = [c for c in df.columns if c != 'n_rooms']
df['weight'] = df.groupby(all_cols, dropna=False)['hotel'].transform('size')     # hanya untuk simulasi bisnis
df_model = df.drop_duplicates(subset=all_cols).reset_index(drop=True)
```

Opsi B (referensi):

```python
from sklearn.model_selection import GroupShuffleSplit
groups = pd.util.hash_pandas_object(df, index=False)
train_idx, test_idx = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(x, y, groups))
```

## 5. Keputusan sementara dan alasannya

- **Dipakai: Opsi A (hapus).** Alasan: `n_rooms` tidak dapat dipastikan tersedia saat model dipakai di produksi, dan untuk menyederhanakan proyek.
- Laporkan kedua angka dengan jelas:
  - 27,5% per reservasi unik (dasar model),
  - 37% per baris pada data mentah (batas atas).
- Tuliskan di bagian Limitations bahwa 46% pembatalan berada di baris duplikat yang dibuang, sehingga hasil model mungkin kurang mewakili pembatalan massal oleh rombongan atau agen.

## 6. Rencana pembanding (setelah notebook utama selesai)

Bandingkan skor model (PR-AUC, Precision, Recall) dan hasil simulasi *net revenue* pada tiga skenario:

1. Duplikat dihapus (utama).
2. Duplikat dipertahankan dengan split berbasis grup (Opsi B).
3. Duplikat dipertahankan tanpa penanganan (hanya sebagai ilustrasi kebocoran).

Evaluasi juga **per segmen** (Groups, Offline TA/TO, lainnya) untuk melihat apakah model buruk pada segmen yang paling banyak terdampak duplikat.

## 7. Catatan penting tentang hasil benchmark yang sudah ada

Skor Dummy pada tabel benchmark awal adalah **0,3708**, setara prevalensi 37%. Itu menandakan benchmark tersebut dijalankan pada data yang **belum** dihapus duplikatnya. Dengan duplikat dihapus, baseline seharusnya sekitar **0,27**. Karena baris identik dapat berada di lipatan latih dan validasi sekaligus, skor lama (RF 0,926, XGBoost 0,922, LightGBM 0,917) kemungkinan terlalu tinggi. **Benchmark harus dijalankan ulang pada data yang sudah dibersihkan.**
