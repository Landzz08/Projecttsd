
import os
import numpy as np
import librosa
from tqdm import tqdm

# ==========================================
# 1. KONFIGURASI
# ==========================================

DATASET_PATH = r"D:\SER-CNN-RAVDESS\dataset"
OUTPUT_PATH = r"D:\SER-CNN-RAVDESS\outputs"

SAMPLE_RATE = 22050
DURATION = 3
OFFSET = 0.5

N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128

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

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ==========================================
# 2. MENGUMPULKAN FILE AUDIO
# ==========================================

audio_files = []

for actor_folder in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    for filename in sorted(os.listdir(actor_path)):

        if filename.startswith("03-01-") and filename.endswith(".wav"):
            audio_files.append(
                os.path.join(actor_path, filename)
            )

print("Jumlah audio ditemukan:", len(audio_files))

# ==========================================
# 3. PREPROCESSING AUDIO
# ==========================================

def preprocess_audio(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    start_sample = int(OFFSET * SAMPLE_RATE)
    target_length = int(DURATION * SAMPLE_RATE)

    audio = audio[
        start_sample:start_sample + target_length
    ]

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )

    max_amplitude = np.max(np.abs(audio))

    if max_amplitude > 0:
        audio = audio / max_amplitude

    return audio


# ==========================================
# 4. EKSTRAKSI MEL SPECTROGRAM
# ==========================================

def extract_mel_spectrogram(audio):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=0,
        fmax=8000,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db


# ==========================================
# 5. MEMPROSES SELURUH AUDIO
# ==========================================

X = []
y = []
actors = []
filenames = []

failed_files = []

print("\nMemulai ekstraksi Mel Spectrogram...")

for file_path in tqdm(audio_files):

    try:

        filename = os.path.basename(file_path)

        # Format nama file RAVDESS:
        # modality-vocal_channel-emotion-intensity-statement-repetition-actor.wav

        parts = filename.split("-")

        emotion_code = parts[2]
        actor_id = parts[6].replace(".wav", "")

        emotion = EMOTIONS[emotion_code]

        # Preprocessing
        audio = preprocess_audio(file_path)

        # Ekstraksi Mel Spectrogram
        mel_db = extract_mel_spectrogram(audio)

        X.append(mel_db)
        y.append(emotion)
        actors.append(int(actor_id))
        filenames.append(filename)

    except Exception as e:

        failed_files.append(filename)

        print("\nGagal memproses:", file_path)
        print("Error:", e)


# ==========================================
# 6. MENGUBAH KE NUMPY ARRAY
# ==========================================

X = np.array(X, dtype=np.float32)
y = np.array(y)
actors = np.array(actors)
filenames = np.array(filenames)

print("\n=== HASIL EKSTRAKSI ===")
print("Jumlah data berhasil:", len(X))
print("Ukuran X:", X.shape)
print("Ukuran y:", y.shape)
print("Jumlah file gagal:", len(failed_files))


# ==========================================
# 7. MENYIMPAN HASIL
# ==========================================

output_file = os.path.join(
    OUTPUT_PATH,
    "ravdess_mel_dataset.npz"
)

np.savez_compressed(
    output_file,
    X=X,
    y=y,
    actors=actors,
    filenames=filenames
)

print("\nDataset berhasil disimpan:")
print(output_file)

print("\nProses ekstraksi selesai!")
