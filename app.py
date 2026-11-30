import streamlit as st
import numpy as np
import librosa
import torch
import torch.nn as nn
import sounddevice as sd
import soundfile as sf
import io
import base64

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

# Nama dan warna sesuai desain mockup
EMOTION_UI = {
    "angry": ("Marah", "#E53935"),
    "sad": ("Sedih", "#2F6FED"),
    "happy": ("Bahagia", "#F8C21B"),
    "neutral": ("Netral", "#7A8794"),
    "calm": ("Tenang", "#26A69A"),
    "disgust": ("Jijik", "#7CB342"),
    "fearful": ("Takut", "#8E5BD9"),
    "surprised": ("Terkejut", "#FB8C00"),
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
# 2. IKON SVG KUSTOM (SESUAI MOCKUP)
# ==========================================

def get_mic_button_svg_uri():
    """Ikon mikrofon putih untuk tombol bulat merah di beranda."""
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="white" width="52px" height="52px">
        <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/>
        <path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/>
    </svg>'''
    b64 = base64.b64encode(svg.encode('utf-8')).decode('utf-8')
    return f"data:image/svg+xml;base64,{b64}"


def mic_analyzing_svg():
    """Ikon mikrofon merah besar pada layar Menganalisis Suara."""
    return '''
    <svg viewBox="0 0 24 24" width="130" height="130" fill="#E53935">
        <path d="M12 14.5c2.21 0 4-1.79 4-4V5.5c0-2.21-1.79-4-4-4s-4 1.79-4 4v5c0 2.21 1.79 4 4 4z"/>
        <path d="M18.5 10.5c0 3.59-2.91 6.5-6.5 6.5s-6.5-2.91-6.5-6.5H3.5c0 4.35 3.26 7.94 7.5 8.43V22h-3v2h8v-2h-3v-3.07c4.24-.49 7.5-4.08 7.5-8.43h-2z"/>
    </svg>
    '''


def gear_svg():
    """Ikon roda gigi abu-abu di pojok kanan atas."""
    return '''
    <svg viewBox="0 0 24 24" width="26" height="26" fill="#5F6D7E">
        <path d="M19.14,12.94c0.04-0.3,0.06-0.61,0.06-0.94c0-0.32-0.02-0.64-0.07-0.94l2.03-1.58c0.18-0.14,0.23-0.41,0.12-0.61 l-1.92-3.32c-0.12-0.22-0.37-0.29-0.59-0.22l-2.39,0.96c-0.5-0.38-1.03-0.7-1.62-0.94L14.4,2.81c-0.04-0.24-0.24-0.41-0.48-0.41 h-3.84c-0.24,0-0.43,0.17-0.47,0.41L9.25,5.35C8.66,5.59,8.12,5.92,7.63,6.29L5.24,5.33c-0.22-0.08-0.47,0-0.59,0.22L2.74,8.87 C2.62,9.08,2.66,9.34,2.86,9.48l2.03,1.58C4.84,11.36,4.8,11.69,4.8,12s0.02,0.64,0.07,0.94l-2.03,1.58 c-0.18,0.14-0.23,0.41-0.12,0.61l1.92,3.32c0.12,0.22,0.37,0.29,0.59,0.22l2.39-0.96c0.5,0.38,1.03,0.7,1.62,0.94l0.36,2.54 c0.05,0.24,0.24,0.41,0.48,0.41h3.84c0.24,0,0.44-0.17,0.47-0.41l0.36-2.54c0.59-0.24,1.13-0.56,1.62-0.94l2.39,0.96 c0.22,0.08,0.47,0,0.59-0.22l1.92-3.32c0.12-0.22,0.07-0.47-0.12-0.61L19.14,12.94z M12,15.6c-1.98,0-3.6-1.62-3.6-3.6 s1.62-3.6,3.6-3.6s3.6,1.62,3.6,3.6S13.98,15.6,12,15.6z"/>
    </svg>
    '''


def emotion_face_svg(emotion, size=54):
    """Ikon wajah minimalis flat sesuai desain pada gambar."""
    _, color = EMOTION_UI[emotion]
    expressions = {
        "angry": '''
            <path d="M27 33 L38 39" stroke="white" stroke-width="4" stroke-linecap="round"/>
            <path d="M73 33 L62 39" stroke="white" stroke-width="4" stroke-linecap="round"/>
            <circle cx="34" cy="44" r="3.5" fill="white"/>
            <circle cx="66" cy="44" r="3.5" fill="white"/>
            <path d="M35 67 Q50 56 65 67" stroke="white" stroke-width="4.5" fill="none" stroke-linecap="round"/>
        ''',
        "sad": '''
            <circle cx="35" cy="43" r="4" fill="white"/>
            <circle cx="65" cy="43" r="4" fill="white"/>
            <path d="M35 67 Q50 55 65 67" stroke="white" stroke-width="4.5" fill="none" stroke-linecap="round"/>
        ''',
        "happy": '''
            <circle cx="35" cy="42" r="4" fill="white"/>
            <circle cx="65" cy="42" r="4" fill="white"/>
            <path d="M33 58 Q50 74 67 58" stroke="white" stroke-width="4.5" fill="none" stroke-linecap="round"/>
        ''',
        "neutral": '''
            <circle cx="35" cy="43" r="4" fill="white"/>
            <circle cx="65" cy="43" r="4" fill="white"/>
            <line x1="35" y1="63" x2="65" y2="63" stroke="white" stroke-width="4.5" stroke-linecap="round"/>
        ''',
        "calm": '''
            <path d="M29 44 Q35 49 41 44" stroke="white" stroke-width="3.8" fill="none" stroke-linecap="round"/>
            <path d="M59 44 Q65 49 71 44" stroke="white" stroke-width="3.8" fill="none" stroke-linecap="round"/>
            <path d="M37 61 Q50 69 63 61" stroke="white" stroke-width="4" fill="none" stroke-linecap="round"/>
        ''',
        "disgust": '''
            <path d="M29 40 L41 44 L29 48" stroke="white" stroke-width="3.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M71 40 L59 44 L71 48" stroke="white" stroke-width="3.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M33 65 Q41 59 50 65 Q59 71 67 65" stroke="white" stroke-width="4" fill="none" stroke-linecap="round"/>
        ''',
        "fearful": '''
            <circle cx="35" cy="42" r="4.5" fill="white"/>
            <circle cx="65" cy="42" r="4.5" fill="white"/>
            <ellipse cx="50" cy="64" rx="9" ry="6" stroke="white" stroke-width="4" fill="none"/>
        ''',
        "surprised": '''
            <circle cx="35" cy="40" r="4.5" fill="white"/>
            <circle cx="65" cy="40" r="4.5" fill="white"/>
            <circle cx="50" cy="64" r="8" stroke="white" stroke-width="4" fill="none"/>
        '''
    }
    inner = expressions.get(emotion, expressions["neutral"])
    return f'''
    <svg viewBox="0 0 100 100" width="{size}" height="{size}" style="min-width:{size}px; display:block;">
        <circle cx="50" cy="50" r="48" fill="{color}"/>
        {inner}
    </svg>
    '''


# ==========================================
# 3. CSS (DESAIN PRESISI SESUAI MOCKUP)
# ==========================================

MIC_ICON_URI = get_mic_button_svg_uri()

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

#MainMenu, header, footer, [data-testid="stToolbar"] {{
    visibility: hidden;
    display: none;
}}

.stApp {{
    background: #1E1E1E;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.block-container {{
    max-width: 412px !important;
    padding: 1.6rem 1.4rem 2.2rem !important;
    background: #FFFFFF;
    min-height: 100vh;
    box-shadow: 0 10px 35px rgba(0,0,0,0.35);
}}

/* ---------- Top Header & Waveform ---------- */
.top-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
}}

.wave {{
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 3px;
}}

.wave span {{
    width: 2.5px;
    border-radius: 99px;
    background: #E53935;
    display: inline-block;
}}

.top-row .wave {{
    justify-content: flex-start;
    height: 44px;
    gap: 2.5px;
}}

/* ---------- Layar 1: Beranda ---------- */
.app-title {{
    font-size: 1.85rem;
    font-weight: 500;
    color: #111111;
    margin-top: 2px;
    line-height: 1.15;
    letter-spacing: -0.4px;
}}

.app-sub {{
    color: #555555;
    font-size: 0.92rem;
    line-height: 1.35;
    margin-top: 6px;
}}

.st-key-record_button {{
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
    margin-top: 95px;
}}

.st-key-record_button > div,
.st-key-record_button .stButton {{
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
}}

.st-key-record_button button {{
    background-color: #E53935 !important;
    background-image: url("{MIC_ICON_URI}") !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    background-size: 54px 54px !important;
    border: none !important;
    border-radius: 50% !important;
    width: 124px !important;
    height: 124px !important;
    min-width: 124px !important;
    padding: 0 !important;
    margin: 0 auto !important;
    box-shadow: 0 8px 22px rgba(229, 57, 53, 0.28) !important;
    transition: transform 0.15s ease, background-color 0.15s ease !important;
}}

.st-key-record_button button p {{
    display: none !important;
}}

.st-key-record_button button:hover,
.st-key-record_button button:focus {{
    background-color: #D32F2F !important;
    transform: scale(1.03);
}}

.hint {{
    text-align: center;
    color: #777777;
    font-size: 0.98rem;
    margin: 22px 0 36px;
}}

.or-divider {{
    display: flex;
    align-items: center;
    text-align: center;
    color: #B0B0B0;
    font-size: 0.78rem;
    margin-bottom: 10px;
}}
.or-divider::before,
.or-divider::after {{
    content: '';
    flex: 1;
    border-bottom: 1px solid #EEEEEE;
}}
.or-divider:not(:empty)::before {{ margin-right: .75em; }}
.or-divider:not(:empty)::after {{ margin-left: .75em; }}

/* ---------- Layar 2: Review ---------- */
.rec-card {{
    border: 1.5px solid #222222;
    border-radius: 42px;
    padding: 46px 18px 34px;
    text-align: center;
    margin-top: 8px;
    background: #FFFFFF;
}}

.rec-card .wave {{
    height: 85px;
    gap: 3.5px;
}}

.rec-card .wave span {{
    width: 3px;
}}

.timer {{
    font-size: 2.75rem;
    font-weight: 500;
    color: #111111;
    margin-top: 14px;
    letter-spacing: 0.5px;
}}

.timer-sub {{
    color: #777777;
    font-size: 0.98rem;
    margin-top: 2px;
}}

.play-circle {{
    width: 68px;
    height: 68px;
    border-radius: 50%;
    background: #FBE3E5;
    margin: 26px auto 0;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.q-title {{
    font-size: 1.18rem;
    font-weight: 500;
    margin-top: 28px;
    color: #111111;
}}

.q-sub {{
    color: #777777;
    margin-top: 6px;
    line-height: 1.38;
    font-size: 0.92rem;
    margin-bottom: 14px;
}}

/* ---------- Layar 3: Menganalisis ---------- */
.mic-box {{
    background: #FBE3E5;
    border-radius: 42px;
    width: 245px;
    height: 225px;
    margin: 38px auto 26px;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.an-wave-wrap {{
    background: #F9F9FB;
    padding: 12px 10px;
    border-radius: 12px;
    margin: 0 auto 24px;
}}

.an-wave-wrap .wave {{
    height: 68px;
    gap: 6px;
}}

.an-wave-wrap .wave span {{
    width: 4px;
}}

.an-title {{
    text-align: center;
    font-size: 1.25rem;
    font-weight: 500;
    color: #111111;
    margin-top: 8px;
}}

.an-sub {{
    text-align: center;
    color: #777777;
    line-height: 1.4;
    margin-top: 14px;
    font-size: 0.92rem;
}}

/* ---------- Layar 4: Hasil ---------- */
.res-card {{
    background: #F3E6EC;
    border-radius: 22px;
    padding: 24px 18px;
    display: flex;
    align-items: center;
    gap: 18px;
    margin-top: 10px;
}}

.res-label {{
    font-size: 1.12rem;
    color: #111111;
    font-weight: 400;
}}

.res-name {{
    font-size: 1.22rem;
    font-weight: 500;
    margin-top: 6px;
}}

.res-desc {{
    font-size: 0.85rem;
    color: #6B6B6B;
    line-height: 1.35;
    margin-top: 8px;
}}

.pct-card {{
    background: #F8F8F8;
    border-radius: 28px;
    padding: 18px 18px 10px;
    margin-top: 18px;
}}

.pct-title {{
    font-size: 0.98rem;
    font-weight: 500;
    margin-bottom: 14px;
    color: #111111;
}}

.pct-row {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 14px;
}}

.pct-name {{
    flex: 1;
    color: #111111;
    font-size: 0.96rem;
}}

.pct-val {{
    color: #111111;
    font-size: 0.95rem;
    font-weight: 500;
}}

/* ---------- Tombol Aksi & Navigasi ---------- */
.stButton > button {{
    border-radius: 30px !important;
    min-height: 46px !important;
    font-weight: 500 !important;
    font-size: 0.96rem !important;
    transition: all 0.15s ease !important;
}}

.st-key-btn_use button,
.st-key-btn_again button {{
    background: #FF0000 !important;
    color: #FFFFFF !important;
    border: none !important;
}}

.st-key-btn_use button:hover,
.st-key-btn_again button:hover {{
    background: #E00000 !important;
    color: #FFFFFF !important;
}}

.st-key-btn_retry button {{
    background: #D9D9D9 !important;
    color: #222222 !important;
    border: none !important;
}}

.st-key-btn_retry button:hover {{
    background: #CCCCCC !important;
}}

/* Tombol Panah Kembali */
.st-key-back_review button,
.st-key-back_analyzing button,
.st-key-back_result button {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #111111 !important;
    padding: 0 !important;
    min-height: 36px !important;
    width: auto !important;
    justify-content: flex-start !important;
}}

.st-key-back_review button p,
.st-key-back_analyzing button p,
.st-key-back_result button p {{
    font-size: 1.85rem !important;
    line-height: 1 !important;
    font-weight: 400 !important;
}}

/* Audio player agar lebih rapi */
audio {{
    width: 100%;
    height: 38px;
    border-radius: 20px;
}}
</style>
""", unsafe_allow_html=True)


def ui(markup):
    """Ratakan HTML agar tidak dianggap code block oleh Markdown."""
    flat = " ".join(
        line.strip() for line in markup.strip().splitlines() if line.strip()
    )
    st.markdown(flat, unsafe_allow_html=True)


# ==========================================
# 4. ARSITEKTUR CNN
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
# 5. LOAD MODEL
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
# 6. VALIDASI DAN PREPROCESSING AUDIO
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

        if sr != SAMPLE_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=SAMPLE_RATE
            )

        if len(audio) < int(1.0 * SAMPLE_RATE):
            raise ValueError("Durasi audio minimal 1 detik.")

        start = int(OFFSET * SAMPLE_RATE)
        target_length = int(DURATION * SAMPLE_RATE)
        audio = audio[start:start + target_length]

        if len(audio) == 0:
            raise ValueError("Audio tidak memiliki bagian yang dapat diproses.")

        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))

        max_amplitude = np.max(np.abs(audio))
        if max_amplitude < 1e-5:
            raise ValueError("Tidak ditemukan suara. Silakan rekam atau pilih audio lain.")

        audio = audio / max_amplitude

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

        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = np.clip((mel_db + 80.0) / 80.0, 0, 1)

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
# 7. PREDIKSI EMOSI
# ==========================================

def predict_emotion(model, audio_bytes):
    features, duration = preprocess_audio(audio_bytes)

    with torch.no_grad():
        outputs = model(features.to(DEVICE))
        probabilities = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

    emotion = EMOTIONS[prediction.item()]
    return (
        emotion,
        confidence.item() * 100,
        probabilities.cpu().numpy()[0],
        duration
    )


# ==========================================
# 8. REKAM AUDIO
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
        sf.write(buffer, audio, SAMPLE_RATE, format="WAV")
        buffer.seek(0)
        return buffer.getvalue()

    except Exception as e:
        raise RuntimeError(f"Tidak dapat mengakses mikrofon: {e}")


# ==========================================
# 9. WAVEFORM & UTILITAS
# ==========================================

def waveform(n=45, scale=0.65):
    pattern = [
        6, 10, 16, 28, 44, 62, 76, 54, 82, 98,
        66, 88, 52, 76, 44, 30, 50, 34, 22, 38,
        24, 14, 18, 10, 6
    ]
    bars = ""
    for i in range(n):
        d = abs(i - n / 2) / (n / 2)
        height = max(4, pattern[i % len(pattern)] * (1 - 0.55 * d) * scale)
        bars += f'<span style="height:{height:.1f}px"></span>'
    return f'<div class="wave">{bars}</div>'


def format_timer(audio_bytes):
    try:
        info = sf.info(io.BytesIO(audio_bytes))
        secs = int(round(info.duration))
    except Exception:
        secs = MAX_RECORD_SECONDS
    return f"{secs // 60:02d}:{secs % 60:02d}"


# ==========================================
# 10. SESSION STATE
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
# 11. LAYAR BERANDA
# ==========================================

if st.session_state.screen == "home":

    ui(f"""
    <div class="top-row">
        {waveform(28, scale=0.45)}
        <div>{gear_svg()}</div>
    </div>
    <div class="app-title">Analisis Emosi Suara</div>
    <div class="app-sub">
        Rekam suara Anda dan temukan<br>
        emosinya dengan mudah
    </div>
    """)

    if st.button(" ", key="record_button"):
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
    ui('<div class="or-divider">ATAU UPLOAD FILE</div>')

    with st.expander("📂 Upload Audio WAV"):
        uploaded_file = st.file_uploader(
            "Pilih file audio WAV",
            type=["wav"],
            key="wav_upload",
            label_visibility="collapsed"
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
# 12. LAYAR REVIEW
# ==========================================

elif st.session_state.screen == "review":

    if st.button("←", key="back_review"):
        reset_app()
        st.rerun()

    timer_text = format_timer(st.session_state.recorded_audio)

    ui(f"""
    <div class="rec-card">
        {waveform(42, scale=0.82)}
        <div class="timer">{timer_text}</div>
        <div class="timer-sub">Durasi rekaman</div>
        <div class="play-circle">
            <svg viewBox="0 0 24 24" width="26" height="26" fill="#E53935">
                <path d="M8 5v14l11-7z"/>
            </svg>
        </div>
    </div>
    <div class="q-title">Gunakan rekaman ini?</div>
    <div class="q-sub">
        Dengarkan kembali rekaman anda<br>
        sebelum melanjutkan?
    </div>
    """)

    st.audio(st.session_state.recorded_audio, format="audio/wav")
    st.write("")

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        if st.button("Ulangi", key="btn_retry", use_container_width=True):
            reset_app()
            st.rerun()

    with c2:
        if st.button("Gunakan", key="btn_use", use_container_width=True):
            st.session_state.screen = "analyzing"
            st.rerun()


# ==========================================
# 13. LAYAR ANALISIS
# ==========================================

elif st.session_state.screen == "analyzing":

    if st.button("←", key="back_analyzing"):
        st.session_state.screen = "review"
        st.rerun()

    ui(f"""
    <div class="mic-box">{mic_analyzing_svg()}</div>
    <div class="an-wave-wrap">{waveform(23, scale=0.68)}</div>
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
        if st.button("Kembali ke Beranda", key="btn_home_error", use_container_width=True):
            reset_app()
            st.rerun()

    if success:
        st.rerun()


# ==========================================
# 14. LAYAR HASIL
# ==========================================

elif st.session_state.screen == "result":

    emotion, confidence, probabilities, duration = st.session_state.result
    name, color = EMOTION_UI[emotion]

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
        {emotion_face_svg(emotion, size=94)}
        <div>
            <div class="res-label">Emosi</div>
            <div class="res-name" style="color:{color}">{name} ({confidence:.0f}%)</div>
            <div class="res-desc">
                Suara anda menunjukkan emosi {name.lower()}
                dengan tingkat kepercayaan yang {level}.
            </div>
        </div>
    </div>
    """)

    top_indices = np.argsort(probabilities)[::-1][:4]
    rows = ""

    for i in top_indices:
        emo_key = EMOTIONS[i]
        n, _ = EMOTION_UI[emo_key]
        value = probabilities[i] * 100

        rows += (
            f'<div class="pct-row">'
            f'{emotion_face_svg(emo_key, size=54)}'
            f'<div class="pct-name">{n}</div>'
            f'<div class="pct-val">{value:.0f}%</div>'
            f'</div>'
        )

    ui(f"""
    <div class="pct-card">
        <div class="pct-title">Persentase Emosi</div>
        {rows}
    </div>
    """)

    st.caption(
        f"Durasi audio: {duration:.2f} detik • Akurasi model testing: 49,58%."
    )
    st.write("")

    if st.button("↻  Analisis Lagi", key="btn_again", use_container_width=True):
        reset_app()
        st.rerun()