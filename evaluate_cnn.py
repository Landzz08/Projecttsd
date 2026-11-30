
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. KONFIGURASI
# ==========================================

DATA_PATH = r"D:\SER-CNN-RAVDESS\outputs\split_dataset.npz"

MODEL_PATH = r"D:\SER-CNN-RAVDESS\models\best_ser_cnn.pth"

OUTPUT_DIR = r"D:\SER-CNN-RAVDESS\outputs"

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device yang digunakan:", DEVICE)


# ==========================================
# 2. MEMUAT DATA TESTING
# ==========================================

print("\nMemuat data testing...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Dataset split tidak ditemukan!")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model terbaik tidak ditemukan!")

data = np.load(DATA_PATH, allow_pickle=True)

X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int64)

class_names = data["class_names"].astype(str).tolist()

print("Jumlah data testing:", len(X_test))
print("Kelas emosi:", class_names)

if len(X_test) == 0:
    raise ValueError("Data testing kosong!")

if X_test.ndim != 4 or X_test.shape[1] != 1:
    raise ValueError("Bentuk input testing tidak sesuai!")


# ==========================================
# 3. NORMALISASI DATA
# ==========================================

X_test = np.clip(
    (X_test + 80.0) / 80.0,
    0.0,
    1.0
)

test_dataset = TensorDataset(
    torch.from_numpy(X_test),
    torch.from_numpy(y_test)
)

test_loader = DataLoader(
    test_dataset,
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

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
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


# ==========================================
# 5. MEMUAT MODEL TERBAIK
# ==========================================

print("\nMemuat model terbaik...")

try:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
except TypeError:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

saved_classes = [
    str(name) for name in checkpoint["class_names"]
]

if saved_classes != class_names:
    raise ValueError(
        "Urutan kelas pada model dan dataset tidak sama!"
    )

model = SER_CNN(
    num_classes=len(class_names)
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model berhasil dimuat!")
print("Best validation loss:", checkpoint["best_val_loss"])


# ==========================================
# 6. PREDIKSI DATA TESTING
# ==========================================

print("\nMelakukan prediksi data testing...")

all_predictions = []
all_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(DEVICE)

        outputs = model(inputs)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)


# ==========================================
# 7. MENGHITUNG METRIK EVALUASI
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

print("\n======================================")
print("HASIL EVALUASI MODEL CNN")
print("======================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")


# ==========================================
# 8. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
    digits=4
)

print("\n=== CLASSIFICATION REPORT ===")
print(report)

report_path = os.path.join(
    OUTPUT_DIR,
    "classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("HASIL EVALUASI CNN RAVDESS\n\n")

    file.write(f"Accuracy  : {accuracy * 100:.2f}%\n")
    file.write(f"Precision : {precision * 100:.2f}%\n")
    file.write(f"Recall    : {recall * 100:.2f}%\n")
    file.write(f"F1-Score  : {f1 * 100:.2f}%\n\n")

    file.write(report)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix - CNN RAVDESS")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")

plt.tight_layout()

cm_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 10. MENYIMPAN METRIK
# ==========================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "evaluation_metrics.txt"
)

with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("EVALUASI CNN RAVDESS\n")
    file.write("====================\n")

    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Precision: {precision * 100:.2f}%\n")
    file.write(f"Recall: {recall * 100:.2f}%\n")
    file.write(f"F1-Score: {f1 * 100:.2f}%\n")


# ==========================================
# 11. SELESAI
# ==========================================

print("\n======================================")
print("EVALUASI MODEL SELESAI")
print("======================================")

print("Classification Report:", report_path)
print("Confusion Matrix:", cm_path)
print("Evaluation Metrics:", metrics_path)
