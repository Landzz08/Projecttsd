
import os
import pandas as pd

# Lokasi utama dataset
DATASET_PATH = r"D:\SER-CNN-RAVDESS\dataset"

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

data = []

# Membaca seluruh folder Actor_01 sampai Actor_24
for actor_folder in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    for filename in os.listdir(actor_path):

        if not filename.lower().endswith(".wav"):
            continue

        parts = filename.replace(".wav", "").split("-")

        if len(parts) != 7:
            continue

        modality = parts[0]
        vocal_channel = parts[1]
        emotion_code = parts[2]
        actor = parts[6]

        # Audio-only dan speech
        if modality != "03" or vocal_channel != "01":
            continue

        if emotion_code not in EMOTIONS:
            continue

        data.append({
            "filename": filename,
            "filepath": os.path.join(actor_path, filename),
            "emotion": EMOTIONS[emotion_code],
            "actor": actor
        })

df = pd.DataFrame(data)

print("====================================")
print("HASIL PEMERIKSAAN DATASET RAVDESS")
print("====================================")

if df.empty:
    print("Tidak ada file audio yang berhasil dibaca.")
    print("Periksa kembali struktur dan nama file dataset.")
else:
    print("Jumlah audio speech:", len(df))

    print("\nJumlah audio per emosi:")
    print(df["emotion"].value_counts().sort_index())

    print("\nJumlah aktor:", df["actor"].nunique())

    print("\nContoh data:")
    print(df.head(10))

    print("\nDataset berhasil dibaca!")
