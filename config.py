"""Общи настройки за целия проект."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT = ROOT / "checkpoints" / "snn_kws.pt"

# Аудио
SAMPLE_RATE = 16000
CLIP_SAMPLES = SAMPLE_RATE          # 1 секунда на пример

# Признаци (log-mel спектрограма)
N_FFT = 512
WIN_LENGTH = 400                    # 25 ms
HOP_LENGTH = 160                    # 10 ms  -> 98 кадъра за 1 s
N_MELS = 40
FMIN, FMAX = 20.0, 7600.0

# SNN: всеки времеви стъпка на мрежата = FRAMES_PER_STEP аудио кадъра
FRAMES_PER_STEP = 2                 # 98 кадъра -> 49 времеви стъпки

# Класове: индексът е изходът на мрежата
CLASSES = ["light", "dark", "unknown", "silence"]
