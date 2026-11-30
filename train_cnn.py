
import os
import csv
import random
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ==========================================
# 1. KONFIGURASI
# ==========================================

DATA_PATH = r"D:\SER-CNN-RAVDESS\outputs\split_dataset.npz"
MODEL_DIR = r"D:\SER-CNN-RAVDESS\models"
OUTPUT_DIR = r"D:\SER-CNN-RAVDESS\outputs"

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 8
RANDOM_SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Reproducibility
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device yang digunakan:", DEVICE)


# ==========================================
# 2. MEMUAT DATASET
# ==========================================

print("\nMemuat dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}"
    )

data = np.load(DATA_PATH, allow_pickle=True)

X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int64)

X_val = data["X_val"].astype(np.float32)
y_val = data["y_val"].astype(np.int64)

class_names = data["class_names"].astype(str)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Kelas emosi:", class_names.tolist())

# Memastikan bentuk input sesuai CNN
if X_train.ndim != 4 or X_train.shape[1] != 1:
    raise ValueError(
        "Bentuk X_train harus (jumlah_data, 1, 128, 259)"
    )

if len(X_train) == 0 or len(X_val) == 0:
    raise ValueError("Data training atau validation kosong!")

# Normalisasi Mel Spectrogram dari -80..0 dB menjadi 0..1
X_train = np.clip((X_train + 80.0) / 80.0, 0.0, 1.0)
X_val = np.clip((X_val + 80.0) / 80.0, 0.0, 1.0)


# ==========================================
# 3. DATASET DAN AUGMENTASI
# ==========================================

class AudioDataset(Dataset):

    def __init__(self, features, labels, augment=False):
        self.features = features
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):

        x = torch.from_numpy(
            self.features[index].copy()
        )

        y = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        if self.augment:

            # Penambahan noise ringan
            if random.random() < 0.5:
                noise = torch.randn_like(x) * 0.015
                x = x + noise

            # Frequency masking sederhana
            if random.random() < 0.3:
                freq_width = random.randint(1, 12)
                freq_start = random.randint(
                    0, x.shape[1] - freq_width
                )
                x[:, freq_start:freq_start + freq_width, :] = 0

            # Time masking sederhana
            if random.random() < 0.3:
                time_width = random.randint(1, 20)
                time_start = random.randint(
                    0, x.shape[2] - time_width
                )
                x[:, :, time_start:time_start + time_width] = 0

            x = torch.clamp(x, 0.0, 1.0)

        return x, y


train_dataset = AudioDataset(
    X_train,
    y_train,
    augment=True
)

val_dataset = AudioDataset(
    X_val,
    y_val,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 4. ARSITEKTUR CNN
# ==========================================

class SER_CNN(nn.Module):

    def __init__(self, num_classes):

        super(SER_CNN, self).__init__()

        self.features = nn.Sequential(

            # Blok CNN 1
            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            # Blok CNN 2
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),

            # Blok CNN 3
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            # Blok CNN 4
            nn.Conv2d(
                128, 256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 8))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 4 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


model = SER_CNN(
    num_classes=len(class_names)
).to(DEVICE)

print("\n=== ARSITEKTUR MODEL ===")
print(model)


# ==========================================
# 5. LOSS DAN OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 6. FUNGSI TRAINING
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# ==========================================
# 7. FUNGSI VALIDATION
# ==========================================

def validate():

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            total_loss += (
                loss.item() * inputs.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# ==========================================
# 8. PROSES TRAINING
# ==========================================

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_val_loss = float("inf")
epochs_without_improvement = 0

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_ser_cnn.pth"
)

print("\n======================================")
print("MEMULAI TRAINING CNN")
print("======================================")

for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch()

    val_loss, val_acc = validate()

    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_acc)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Train Acc: {train_acc * 100:.2f}% "
        f"| Val Loss: {val_loss:.4f} "
        f"| Val Acc: {val_acc * 100:.2f}%"
    )

    # Simpan model terbaik berdasarkan validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names.tolist(),
                "sample_rate": 22050,
                "duration": 3,
                "offset": 0.5,
                "n_fft": 1024,
                "hop_length": 256,
                "n_mels": 128,
                "best_val_loss": best_val_loss
            },
            MODEL_PATH
        )

        print("Model terbaik berhasil disimpan!")

    else:

        epochs_without_improvement += 1

    # Early stopping
    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping aktif.")
        print("Training dihentikan karena validation tidak membaik.")
        break


# ==========================================
# 9. MENYIMPAN RIWAYAT TRAINING
# ==========================================

history_path = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)

with open(
    history_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    ])

    for i in range(len(history["train_loss"])):

        writer.writerow([
            i + 1,
            history["train_loss"][i],
            history["train_accuracy"][i],
            history["val_loss"][i],
            history["val_accuracy"][i]
        ])


# ==========================================
# 10. GRAFIK TRAINING
# ==========================================

epochs_range = range(
    1,
    len(history["train_loss"]) + 1
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Training dan Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)

plt.plot(
    epochs_range,
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training dan Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

graph_path = os.path.join(
    OUTPUT_DIR,
    "training_graph.png"
)

plt.savefig(
    graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 11. SELESAI
# ==========================================

print("\n======================================")
print("TRAINING CNN SELESAI")
print("======================================")

print("Model terbaik:", MODEL_PATH)
print("Riwayat training:", history_path)
print("Grafik training:", graph_path)

print(
    "Best validation loss:",
    round(best_val_loss, 4)
)

print(
    "Best validation accuracy:",
    round(max(history["val_accuracy"]) * 100, 2),
    "%"
)
