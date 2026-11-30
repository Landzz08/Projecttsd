import streamlit as st
import numpy as np
import librosa
import torch
import torch.nn as nn
import sounddevice as sd
import soundfile as sf
import io

# ==========================================
# 1. KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="Analisis Emosi Suara",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

EMOTIONS = [
    "angry", "calm", "disgust", "fearful",
    "happy", "neutral", "sad", "surprised"
]

EMOTION_UI = {
    "angry": ("Marah", "😠", "#E53935"),
    "sad": ("Sedih", "😢", "#2F6FED"),
    "happy": ("Bahagia", "😊", "#F8C21B"),
    "neutral": ("Netral", "😐", "#7A8794"),
    "calm": ("Tenang", "😌", "#26A69A"),
    "disgust": ("Jijik", "🤢", "#7CB342"),
    "fearful": ("Takut", "😨", "#8E5BD9"),
    "surprised": ("Terkejut", "😲", "#FB8C00"),
}

SAMPLE_RATE = 22050
DURATION = 3
OFFSET = 0.5
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
MAX_RECORD_SECONDS = 5

DEVICE = torch.device("cpu")


# ==========================================
# 2. CSS (RESPONSIVE)
# ==========================================

st.markdown("""
<style>
#MainMenu, header, footer { visibility: hidden; }

.stApp { background: #F3F3F3; }

.block-container {
    max-width: 440px !important;
    padding: 1.5rem 1.3rem 2rem !important;
    background: #FFFFFF;
    min-height: 100vh;
    box-shadow: 0 0 25px rgba(0,0,0,.08);
}

/* ---------- Beranda ---------- */
.top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.app-title {
    font-size: clamp(1.7rem, 7vw, 2rem);
    font-weight: 500;
    color: #111;
    margin-top: 6px;
    line-height: 1.15;
}

.app-sub {
    color: #444;
    font-size: .9rem;
    line-height: 1.3;
    margin-top: 6px;
}

.wave {
    display: flex;
    justify-content: center;
    align-items: center;
    height: 65px;
    gap: 4px;
}

.wave span {
    width: 3px;
    border-radius: 10px;
    background: #E53935;
}

.top-row .wave {
    justify-content: flex-start;
    height: 50px;
    gap: 3px;
}

.gear { font-size: 28px; color: #5a6a7a; }

.st-key-record_button {
    display: flex;
    justify-content: center;
    margin-top: 60px;
}

.st-key-record_button button {
    background: #E53935;
    border: none;
    border-radius: 50%;
    width: 130px;
    height: 130px;
    padding: 0;
    box-shadow: 0 6px 18px rgba(229,57,53,.3);
}

.st-key-record_button button p {
    font-size: 48px;
    line-height: 1;
}

.st-key-record_button button:hover,
.st-key-record_button button:focus {
    background: #D32F2F;
    border: none;
    color: #fff;
}

.hint {
    text-align: center;
    color: #777;
    font-size: 1.05rem;
    letter-spacing: .3px;
    margin: 18px 0 22px;
}

.or-text {
    text-align: center;
    color: #999;
    font-size: .85rem;
    margin-bottom: 8px;
}

/* ---------- Review ---------- */
.rec-card {
    border: 1.5px solid #111;
    border-radius: 40px;
    padding: 30px 15px 25px;
    text-align: center;
    margin-top: 10px;
}

.timer { font-size: 2.6rem; font-weight: 500; color: #111; }
.timer-sub { color: #777; font-size: 1.05rem; }

.play {
    width: 70px;
    height: 70px;
    border-radius: 50%;
    background: #FBE3E5;
    margin: 20px auto 0;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.8rem;
    color: #E53935;
}

.q-title { font-size: 1.25rem; margin-top: 24px; color: #111; }
.q-sub { color: #777; margin-top: 8px; line-height: 1.35; font-size: .95rem; }

/* ---------- Analisis ---------- */
.mic-box {
    background: #FBE3E5;
    border-radius: 40px;
    max-width: 250px;
    height: 220px;
    margin: 30px auto 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 100px;
}

.an-title { text-align: center; font-size: 1.35rem; color: #111; margin-top: 12px; }
.an-sub { text-align: center; color: #777; line-height: 1.35; margin: 15px 0; font-size: .95rem; }

/* ---------- Hasil ---------- */
.res-card {
    background: #F0E4EA;
    border-radius: 22px;
    padding: 22px 18px;
    display: flex;
    align-items: flex-start;
    gap: 18px;
    margin-top: 15px;
}

.face {
    width: 90px;
    height: 90px;
    min-width: 90px;
    border-radius: 50%;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 2.8rem;
}

.res-label { font-size: 1.15rem; color: #111; margin-top: 8px; }
.res-name { font-size: 1.3rem; font-weight: 500; margin-top: 6px; }
.res-desc { font-size: .9rem; color: #666; line-height: 1.3; margin-top: 8px; }

.pct-card {
    background: #F8F8F8;
    border-radius: 28px;
    padding: 16px 16px 8px;
    margin-top: 16px;
}

.pct-title { font-size: 1rem; margin-bottom: 10px; color: #111; }

.pct-row {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 12px;
}

.pct-face {
    width: 54px;
    height: 54px;
    min-width: 54px;
    border-radius: 50%;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 1.8rem;
}

.pct-name { flex: 1; color: #111; }
.pct-val { color: #111; }

/* ---------- Tombol ---------- */
.stButton > button {
    border-radius: 30px;
    min-height: 46px;
}

.st-key-btn_use button,
.st-key-btn_again button {
    background: #FF0000;
    color: #fff;
    border: none;
}

.st-key-btn_use button:hover,
.st-key-btn_again button:hover {
    background: #E00000;
    color: #fff;
    border: none;
}

.st-key-btn_retry button {
    background: #D9D9D9;
    color: #222;
    border: none;
}

.st-key-btn_retry button:hover {
    background: #CFCFCF;
    color: #222;
    border: none;
}

/* Tombol kembali (panah) */
.st-key-back_review button,
.st-key-back_analyzing button,
.st-key-back_result button {
    background: transparent;
    border: none;
    box-shadow: none;
    color: #111;
    padding: 0;
    min-height: 36px;
    justify-content: flex-start;
}

.st-key-back_review button p,
.st-key-back_analyzing button p,
.st-key-back_result button p {
    font-size: 1.9rem;
    line-height: 1;
}

@media (max-width: 480px) {
    .block-container { padding: 1rem .8rem 2rem !important; }
    .res-card { padding: 16px 14px; gap: 12px; }
    .face { width: 70px; height: 70px; min-width: 70px; font-size: 2.2rem; }
    .res-name { font-size: 1.1rem; }
}
</style>
""", unsafe_allow_html=True)


def ui(markup):
    """Ratakan HTML agar tidak dianggap code block oleh Markdown."""
    flat = " ".join(
        line.strip() for line in markup.strip().splitlines() if line.strip()
    )
    st.markdown(flat, unsafe_allow_html=True)


# ==========================================
# 3. ARSITEKTUR CNN
# ==========================================

class SER_CNN(nn.Module):
    def __init__(self, num_classes):
        super(SER_CNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            nn.Conv2d(128, 256, 3, padding=1),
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
        return self.classifier(self.features(x))


# ==========================================
# 4. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = SER_CNN(len(EMOTIONS))

    checkpoint = torch.load(
        "models/best_ser_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# 5. VALIDASI DAN PREPROCESSING AUDIO
# ==========================================

def preprocess_audio(audio_bytes):

    try:
        audio, sr = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
            always_2d=False
        )

        if sr <= 0:
            raise ValueError("Sample rate audio tidak valid.")

        if audio.size == 0:
            raise ValueError("Audio kosong.")

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio memiliki nilai yang tidak valid.")

        if len(audio) < int(1.0 * sr):
            raise ValueError("Durasi audio minimal 1 detik.")

        duration = len(audio) / sr

        # Resampling ke 22050 Hz
        if sr != SAMPLE_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=SAMPLE_RATE
            )

        if len(audio) < int(1.0 * SAMPLE_RATE):
            raise ValueError("Durasi audio minimal 1 detik.")

        # Offset dan crop sesuai training
        start = int(OFFSET * SAMPLE_RATE)
        target_length = int(DURATION * SAMPLE_RATE)

        audio = audio[start:start + target_length]

        if len(audio) == 0:
            raise ValueError("Audio tidak memiliki bagian yang dapat diproses.")

        if len(audio) < target_length:
            audio = np.pad(
                audio,
                (0, target_length - len(audio))
            )

        # Validasi suara kosong / terlalu senyap
        max_amplitude = np.max(np.abs(audio))

        if max_amplitude < 1e-5:
            raise ValueError("Tidak ditemukan suara. Silakan rekam atau pilih audio lain.")

        # Peak normalization
        audio = audio / max_amplitude

        # Mel Spectrogram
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

        mel_db = np.clip(
            (mel_db + 80.0) / 80.0,
            0,
            1
        )

        if not np.all(np.isfinite(mel_db)):
            raise ValueError("Gagal menghasilkan fitur Mel Spectrogram.")

        mel_tensor = torch.tensor(
            mel_db,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        return mel_tensor, duration

    except Exception as e:
        raise ValueError(str(e))


# ==========================================
# 6. PREDIKSI EMOSI
# ==========================================

def predict_emotion(model, audio_bytes):

    features, duration = preprocess_audio(audio_bytes)

    with torch.no_grad():

        outputs = model(features.to(DEVICE))

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    emotion = EMOTIONS[prediction.item()]

    return (
        emotion,
        confidence.item() * 100,
        probabilities.cpu().numpy()[0],
        duration
    )


# ==========================================
# 7. REKAM AUDIO
# ==========================================

def record_audio():

    try:
        audio = sd.rec(
            int(MAX_RECORD_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = audio.flatten()

        if len(audio) == 0:
            raise ValueError("Rekaman kosong.")

        buffer = io.BytesIO()

        sf.write(
            buffer,
            audio,
            SAMPLE_RATE,
            format="WAV"
        )

        buffer.seek(0)

        return buffer.getvalue()

    except Exception as e:
        raise RuntimeError(
            f"Tidak dapat mengakses mikrofon: {e}"
        )


# ==========================================
# 8. WAVEFORM & UTILITAS
# ==========================================

def waveform(n=45):

    pattern = [
        6, 10, 16, 24, 36, 52, 66, 50, 74, 90,
        60, 80, 48, 70, 40, 28, 44, 30, 20, 34,
        22, 14, 18, 10, 8
    ]

    bars = ""

    for i in range(n):
        d = abs(i - n / 2) / (n / 2)
        height = max(4, pattern[i % len(pattern)] * (1 - 0.6 * d) * 0.65)
        bars += f'<span style="height:{height:.1f}px"></span>'

    return f'<div class="wave">{bars}</div>'


def format_timer(audio_bytes):
    """Hitung durasi asli audio dalam format MM:SS."""
    try:
        info = sf.info(io.BytesIO(audio_bytes))
        secs = int(round(info.duration))
    except Exception:
        secs = MAX_RECORD_SECONDS

    return f"{secs // 60:02d}:{secs % 60:02d}"


# ==========================================
# 9. SESSION STATE
# ==========================================

if "screen" not in st.session_state:
    st.session_state.screen = "home"

if "recorded_audio" not in st.session_state:
    st.session_state.recorded_audio = None

if "result" not in st.session_state:
    st.session_state.result = None


def reset_app():

    st.session_state.recorded_audio = None
    st.session_state.result = None
    st.session_state.screen = "home"


# ==========================================
# 10. LAYAR BERANDA
# ==========================================

if st.session_state.screen == "home":

    ui(f"""
    <div class="top-row">
        {waveform(24)}
        <div class="gear">⚙️</div>
    </div>
    <div class="app-title">Analisis Emosi Suara</div>
    <div class="app-sub">
        Rekam suara Anda dan temukan<br>
        emosinya dengan mudah
    </div>
    """)

    if st.button("🎙️", key="record_button"):

        try:
            with st.spinner("Merekam suara selama 5 detik..."):
                audio = record_audio()

            st.session_state.recorded_audio = audio
            st.session_state.screen = "review"
            go_next = True

        except Exception as e:
            go_next = False
            st.error(str(e))

        if go_next:
            st.rerun()

    ui('<div class="hint">Tekan untuk mulai rekam</div>')
    ui('<div class="or-text">ATAU</div>')

    with st.expander("📂 Upload Audio WAV"):

        uploaded_file = st.file_uploader(
            "Pilih file audio WAV",
            type=["wav"],
            key="wav_upload"
        )

        if uploaded_file is not None:

            st.audio(uploaded_file, format="audio/wav")

            if st.button(
                "Gunakan File Ini",
                key="btn_upload",
                use_container_width=True
            ):
                st.session_state.recorded_audio = uploaded_file.getvalue()
                st.session_state.screen = "review"
                st.rerun()


# ==========================================
# 11. LAYAR REVIEW
# ==========================================

elif st.session_state.screen == "review":

    if st.button("←", key="back_review"):
        reset_app()
        st.rerun()

    timer_text = format_timer(st.session_state.recorded_audio)

    ui(f"""
    <div class="rec-card">
        {waveform(45)}
        <div class="timer">{timer_text}</div>
        <div class="timer-sub">Durasi rekaman</div>
        <div class="play">▶</div>
    </div>
    <div class="q-title">Gunakan rekaman ini?</div>
    <div class="q-sub">
        Dengarkan kembali rekaman Anda<br>
        sebelum melanjutkan?
    </div>
    """)

    st.audio(st.session_state.recorded_audio, format="audio/wav")

    st.write("")

    c1, c2 = st.columns(2)

    with c1:
        if st.button("Ulangi", key="btn_retry", use_container_width=True):
            reset_app()
            st.rerun()

    with c2:
        if st.button("Gunakan", key="btn_use", use_container_width=True):
            st.session_state.screen = "analyzing"
            st.rerun()


# ==========================================
# 12. LAYAR ANALISIS
# ==========================================

elif st.session_state.screen == "analyzing":

    if st.button("←", key="back_analyzing"):
        st.session_state.screen = "review"
        st.rerun()

    ui(f"""
    <div class="mic-box">🎙️</div>
    {waveform(40)}
    <div class="an-title">Menganalisis Suara...</div>
    <div class="an-sub">
        Mohon tunggu sebentar, proses ini<br>
        hanya membutuhkan beberapa detik
    </div>
    """)

    success = False

    try:
        model = load_model()

        emotion, confidence, probabilities, duration = predict_emotion(
            model,
            st.session_state.recorded_audio
        )

        st.session_state.result = (
            emotion,
            confidence,
            probabilities,
            duration
        )

        st.session_state.screen = "result"
        success = True

    except Exception as e:
        st.error(f"Gagal menganalisis audio: {e}")

        if st.button("Kembali ke Beranda", key="btn_home_error"):
            reset_app()
            st.rerun()

    if success:
        st.rerun()


# ==========================================
# 13. LAYAR HASIL
# ==========================================

elif st.session_state.screen == "result":

    emotion, confidence, probabilities, duration = st.session_state.result

    name, icon, color = EMOTION_UI[emotion]

    if confidence >= 70:
        level = "tinggi"
    elif confidence >= 40:
        level = "sedang"
    else:
        level = "rendah"

    if st.button("←", key="back_result"):
        reset_app()
        st.rerun()

    ui(f"""
    <div class="res-card">
        <div class="face" style="background:{color}">{icon}</div>
        <div>
            <div class="res-label">Emosi</div>
            <div class="res-name" style="color:{color}">{name} ({confidence:.2f}%)</div>
            <div class="res-desc">
                Suara Anda menunjukkan emosi {name.lower()}
                dengan tingkat kepercayaan yang {level}.
            </div>
        </div>
    </div>
    """)

    ui(f"""
    <div style="color:#777;font-size:.85rem;margin-top:10px">
        Durasi audio: {duration:.2f} detik
    </div>
    """)

    # Empat emosi dengan probabilitas tertinggi
    top_indices = np.argsort(probabilities)[::-1][:4]

    rows = ""

    for i in top_indices:

        n, ic, col = EMOTION_UI[EMOTIONS[i]]
        value = probabilities[i] * 100

        rows += (
            f'<div class="pct-row">'
            f'<div class="pct-face" style="background:{col}">{ic}</div>'
            f'<div class="pct-name">{n}</div>'
            f'<div class="pct-val">{value:.2f}%</div>'
            f'</div>'
        )

    ui(f"""
    <div class="pct-card">
        <div class="pct-title">Persentase Emosi</div>
        {rows}
    </div>
    """)

    st.caption(
        "Confidence score merupakan probabilitas keluaran model, "
        "bukan jaminan bahwa prediksi benar. Akurasi model pada "
        "data testing adalah 49,58%."
    )

    st.write("")

    if st.button("🔄  Analisis Lagi", key="btn_again", use_container_width=True):
        reset_app()
        st.rerun()