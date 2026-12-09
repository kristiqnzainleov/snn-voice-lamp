"""Зареждане на WAV файлове и изчисляване на log-mel признаци (само numpy)."""
import wave
from pathlib import Path

import numpy as np

from config import (CLIP_SAMPLES, FMAX, FMIN, HOP_LENGTH, N_FFT, N_MELS,
                    SAMPLE_RATE, WIN_LENGTH)


# ---------------------------------------------------------------- WAV I/O
def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    t_in = np.arange(len(x)) / sr_in
    t_out = np.arange(n_out) / sr_out
    return np.interp(t_out, t_in, x).astype(np.float32)


def load_wav(path) -> np.ndarray:
    """Връща моно float32 сигнал в [-1, 1] с честота SAMPLE_RATE."""
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: поддържа се само 16-битов PCM")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return resample(x, sr, SAMPLE_RATE)


def save_wav(path, x: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- микрофон
def pick_mic(arg=None):
    """Избор на микрофон: зададен номер/име, иначе вграденият на MacBook
    (Bluetooth слушалките в режим „разговор“ дават лош, филтриран звук)."""
    import sounddevice as sd
    if arg is not None:
        return int(arg) if str(arg).isdigit() else arg
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and "macbook" in d["name"].lower():
            return i
    return None                                   # системният по подразбиране


# ---------------------------------------------------------- дължина / рязане
def fix_length(x: np.ndarray, n: int = CLIP_SAMPLES) -> np.ndarray:
    """Изрязва/допълва с нули до n семпъла (центрирано)."""
    if len(x) > n:
        start = (len(x) - n) // 2
        return x[start:start + n]
    if len(x) < n:
        left = (n - len(x)) // 2
        return np.pad(x, (left, n - len(x) - left))
    return x


def center_on_energy(x: np.ndarray, n: int = CLIP_SAMPLES) -> np.ndarray:
    """Изрязва n семпъла около „центъра на тежестта“ на енергията (думата)."""
    frame = 160
    m = len(x) // frame
    if m == 0:
        return fix_length(x, n)
    e = (x[: m * frame].reshape(m, frame) ** 2).mean(axis=1)
    e = np.maximum(e - np.median(e), 0)          # маха фоновия шум
    if e.sum() <= 0:
        return fix_length(x, n)
    center = int((np.arange(m) * e).sum() / e.sum() * frame + frame / 2)
    start = int(np.clip(center - n // 2, 0, max(len(x) - n, 0)))
    return fix_length(x[start:start + n], n)


def rms_dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-10))


# ------------------------------------------------------------- log-mel
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def _mel_filterbank() -> np.ndarray:
    n_bins = N_FFT // 2 + 1
    freqs = np.linspace(0, SAMPLE_RATE / 2, n_bins)
    mel_pts = np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((N_MELS, n_bins), dtype=np.float64)
    for i in range(N_MELS):
        lo, c, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return fb


_MEL_FB = _mel_filterbank()
_WINDOW = np.hanning(WIN_LENGTH + 1)[:-1].astype(np.float32)


def log_mel(x: np.ndarray) -> np.ndarray:
    """1 s сигнал -> масив [кадри, N_MELS] (log-mel енергии)."""
    x = fix_length(x.astype(np.float32))
    n_frames = 1 + (len(x) - WIN_LENGTH) // HOP_LENGTH
    idx = np.arange(WIN_LENGTH)[None, :] + HOP_LENGTH * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW
    spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    with np.errstate(all="ignore"):       # фалшиви FP предупреждения от Accelerate на macOS
        mel = spec @ _MEL_FB.T
    return np.log(np.nan_to_num(mel) + 1e-6).astype(np.float32)


N_FRAMES = 1 + (CLIP_SAMPLES - WIN_LENGTH) // HOP_LENGTH
