
import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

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

# ==========================================
# 2. MEMBUAT FOLDER OUTPUT
# ==========================================

os.makedirs(OUTPUT_PATH, exist_ok=True)

print("======================================")
print(" PREPROCESSING AUDIO RAVDESS")
print("======================================")

# ==========================================
# 3. MEMBACA DATASET
# ==========================================

audio_files = []

for actor_folder in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    for filename in sorted(os.listdir(actor_path)):

        if filename.lower().endswith(".wav"):

            # Mengambil audio speech, bukan song
            if filename.startswith("03-01-"):

                file_path = os.path.join(actor_path, filename)
                audio_files.append(file_path)

print(f"\nJumlah audio speech: {len(audio_files)}")

if len(audio_files) == 0:
    raise ValueError(
        "Dataset tidak ditemukan. Periksa lokasi DATASET_PATH."
    )

# ==========================================
# 4. MEMERIKSA AUDIO ASLI
# ==========================================

sample_file = audio_files[0]

audio_original, sr_original = librosa.load(
    sample_file,
    sr=None,
    mono=False
)

print("\n=== KARAKTERISTIK AUDIO ASLI ===")
print("Nama file:", os.path.basename(sample_file))
print("Sample rate:", sr_original)
print("Bentuk audio:", audio_original.shape)

# ==========================================
# 5. FUNGSI PREPROCESSING AUDIO
# ==========================================

def preprocess_audio(file_path):

    # Load audio dan ubah menjadi mono
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Mengambil audio selama 3 detik
    start_sample = int(OFFSET * SAMPLE_RATE)
    target_length = int(DURATION * SAMPLE_RATE)

    audio = audio[start_sample:start_sample + target_length]

    # Padding jika audio kurang dari 3 detik
    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio)),
            mode="constant"
        )

    # Normalisasi amplitudo
    max_amplitude = np.max(np.abs(audio))

    if max_amplitude > 0:
        audio = audio / max_amplitude

    return audio


# ==========================================
# 6. FUNGSI EKSTRAKSI MEL SPECTROGRAM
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

    # Konversi ke desibel
    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return mel_db


# ==========================================
# 7. PREPROCESSING SATU CONTOH AUDIO
# ==========================================

audio = preprocess_audio(sample_file)

mel_db = extract_mel_spectrogram(audio)

print("\n=== HASIL PREPROCESSING ===")
print("Sample rate setelah resampling:", SAMPLE_RATE)
print("Durasi audio:", len(audio) / SAMPLE_RATE, "detik")
print("Jumlah channel setelah mono: 1")
print("Ukuran audio:", audio.shape)
print("Ukuran Mel Spectrogram:", mel_db.shape)
print("Nilai minimum:", np.min(mel_db))
print("Nilai maksimum:", np.max(mel_db))


# ==========================================
# 8. VISUALISASI WAVEFORM
# ==========================================

waveform_path = os.path.join(
    OUTPUT_PATH,
    "waveform.png"
)

plt.figure(figsize=(12, 4))

librosa.display.waveshow(
    audio,
    sr=SAMPLE_RATE
)

plt.title("Waveform Audio Setelah Preprocessing")
plt.xlabel("Waktu (detik)")
plt.ylabel("Amplitudo")

plt.tight_layout()
plt.savefig(
    waveform_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nWaveform berhasil disimpan:")
print(waveform_path)


# ==========================================
# 9. VISUALISASI MEL SPECTROGRAM
# ==========================================

mel_path = os.path.join(
    OUTPUT_PATH,
    "contoh_mel_spectrogram.png"
)

plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mel_db,
    sr=SAMPLE_RATE,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel",
    cmap="magma"
)

plt.colorbar(
    format="%+2.0f dB",
    label="Intensitas (dB)"
)

plt.title("Contoh Mel Spectrogram Audio RAVDESS")
plt.xlabel("Waktu (detik)")
plt.ylabel("Frekuensi Mel")

plt.tight_layout()

plt.savefig(
    mel_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nMel Spectrogram berhasil disimpan:")
print(mel_path)


# ==========================================
# 10. SELESAI
# ==========================================

print("\n======================================")
print(" PREPROCESSING BERHASIL!")
print("======================================")

print("\nLokasi hasil visualisasi:")
print(OUTPUT_PATH)

print("\nFile yang dihasilkan:")
print("- waveform.png")
print("- contoh_mel_spectrogram.png")
