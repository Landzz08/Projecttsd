
import os
import numpy as np
from collections import Counter
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. KONFIGURASI
# ==========================================

INPUT_PATH = r"D:\SER-CNN-RAVDESS\outputs\ravdess_mel_dataset.npz"
OUTPUT_PATH = r"D:\SER-CNN-RAVDESS\outputs\split_dataset.npz"

RANDOM_SEED = 42

# ==========================================
# 2. MEMUAT DATASET
# ==========================================

print("Memuat dataset Mel Spectrogram...")

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"File dataset tidak ditemukan: {INPUT_PATH}"
    )

data = np.load(INPUT_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"].astype(str)
actors = data["actors"].astype(int)
filenames = data["filenames"].astype(str)

print("Jumlah data:", len(X))
print("Ukuran fitur awal:", X.shape)

# ==========================================
# 3. VALIDASI DATA
# ==========================================

if not (len(X) == len(y) == len(actors) == len(filenames)):
    raise ValueError("Jumlah fitur dan label tidak sama!")

if len(X) != 1440:
    raise ValueError(
        f"Jumlah data seharusnya 1440, tetapi ditemukan {len(X)}"
    )

unique_actors = np.unique(actors)

print("Jumlah aktor:", len(unique_actors))

if len(unique_actors) != 24:
    raise ValueError("Dataset seharusnya memiliki 24 aktor!")

# ==========================================
# 4. MEMBAGI AKTOR
# ==========================================

rng = np.random.default_rng(RANDOM_SEED)

shuffled_actors = rng.permutation(unique_actors)

train_actors = shuffled_actors[:17]
val_actors = shuffled_actors[17:20]
test_actors = shuffled_actors[20:24]

print("\n=== PEMBAGIAN AKTOR ===")
print("Training actors:", sorted(train_actors.tolist()))
print("Validation actors:", sorted(val_actors.tolist()))
print("Testing actors:", sorted(test_actors.tolist()))

# ==========================================
# 5. MEMBAGI DATA BERDASARKAN AKTOR
# ==========================================

train_mask = np.isin(actors, train_actors)
val_mask = np.isin(actors, val_actors)
test_mask = np.isin(actors, test_actors)

X_train = X[train_mask]
X_val = X[val_mask]
X_test = X[test_mask]

y_train_text = y[train_mask]
y_val_text = y[val_mask]
y_test_text = y[test_mask]

actors_train = actors[train_mask]
actors_val = actors[val_mask]
actors_test = actors[test_mask]

files_train = filenames[train_mask]
files_val = filenames[val_mask]
files_test = filenames[test_mask]

# ==========================================
# 6. MENGUBAH LABEL MENJADI ANGKA
# ==========================================

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train_text)
y_val = label_encoder.transform(y_val_text)
y_test = label_encoder.transform(y_test_text)

class_names = label_encoder.classes_

print("\n=== LABEL EMOSI ===")

for index, emotion in enumerate(class_names):
    print(f"{index} = {emotion}")

# ==========================================
# 7. MENAMBAHKAN CHANNEL UNTUK CNN
# ==========================================

# Bentuk awal:
# (jumlah_data, 128, 259)

# Bentuk input CNN:
# (jumlah_data, 1, 128, 259)

X_train = X_train[:, np.newaxis, :, :]
X_val = X_val[:, np.newaxis, :, :]
X_test = X_test[:, np.newaxis, :, :]

# ==========================================
# 8. MEMERIKSA DATA LEAKAGE
# ==========================================

assert len(set(train_actors) & set(val_actors)) == 0
assert len(set(train_actors) & set(test_actors)) == 0
assert len(set(val_actors) & set(test_actors)) == 0

print("\nTidak ada aktor yang tumpang tindih.")
print("Pemeriksaan speaker-independent berhasil!")

# ==========================================
# 9. MENAMPILKAN HASIL PEMBAGIAN
# ==========================================

total = len(X)

print("\n=== HASIL PEMBAGIAN DATASET ===")

splits = [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Testing", X_test, y_test)
]

for name, features, labels in splits:
    percentage = len(features) / total * 100

    print(f"\n{name}")
    print("Jumlah data:", len(features))
    print("Persentase:", round(percentage, 2), "%")
    print("Ukuran fitur:", features.shape)
    print("Distribusi emosi:", dict(Counter(
        label_encoder.inverse_transform(labels)
    )))

# ==========================================
# 10. MENYIMPAN DATASET
# ==========================================

np.savez_compressed(
    OUTPUT_PATH,

    X_train=X_train,
    y_train=y_train,

    X_val=X_val,
    y_val=y_val,

    X_test=X_test,
    y_test=y_test,

    actors_train=actors_train,
    actors_val=actors_val,
    actors_test=actors_test,

    files_train=files_train,
    files_val=files_val,
    files_test=files_test,

    class_names=class_names
)

print("\n======================================")
print("PEMBAGIAN DATASET BERHASIL!")
print("======================================")
print("File disimpan di:")
print(OUTPUT_PATH)
