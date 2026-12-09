"""Записване на собствени примери от микрофона.

    python record.py light   --count 30      # казвате „light“ 30 пъти
    python record.py dark    --count 30
    python record.py unknown --count 60      # други думи (показват се подсказки)
    python record.py silence --seconds 60    # тишина / фонов шум на стаята

Всеки пример се записва като 1-секунден WAV в data/<клас>/.
Добавете --auto, за да не натискате Enter преди всеки пример.
"""
import argparse
import random
import time

import numpy as np
import sounddevice as sd

from audio_features import center_on_energy, pick_mic, rms_dbfs, save_wav
from config import CLASSES, CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE
from make_tts_dataset import UNKNOWN_WORDS


def record(seconds: float) -> np.ndarray:
    x = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return x[:, 0]


def record_words(label: str, count: int, auto: bool) -> None:
    out = DATA_DIR / label
    i = 0
    while i < count:
        word = label if label != "unknown" else random.choice(UNKNOWN_WORDS + ["(каквото и да е)"])
        if auto:
            print(f"[{i + 1}/{count}] След сигнала кажете: {word!r}")
            time.sleep(0.7)
        else:
            input(f"[{i + 1}/{count}] Натиснете Enter и кажете: {word!r} ")
        print("  ● запис ...")
        x = record(1.5)
        peak_db = 20 * np.log10(np.abs(x).max() + 1e-10)
        frames = 10 * np.log10((x[: len(x) // 160 * 160].reshape(-1, 160) ** 2).mean(1) + 1e-12)
        contrast = frames.max() - np.median(frames)     # колко думата е над фона
        if contrast < 12:
            print(f"  не чух дума (само {contrast:.0f} dB над фона) – кажете я по-силно/по-близо")
            continue
        clip = center_on_energy(x, CLIP_SAMPLES)
        path = out / f"rec_{time.strftime('%Y%m%d_%H%M%S')}_{i:03d}.wav"
        save_wav(path, clip)
        print(f"  ✓ {path.relative_to(DATA_DIR.parent)}  (пик {peak_db:.0f} dBFS)")
        i += 1


def record_silence(seconds: int) -> None:
    print(f"Записвам {seconds} s фонов шум. Не говорете (може да има обичайни шумове в стаята).")
    time.sleep(1.0)
    x = record(seconds)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    hop = CLIP_SAMPLES // 2                       # 50% припокриване
    n = 0
    for start in range(0, len(x) - CLIP_SAMPLES + 1, hop):
        save_wav(DATA_DIR / "silence" / f"rec_{stamp}_{n:04d}.wav", x[start:start + CLIP_SAMPLES])
        n += 1
    print(f"✓ {n} клипа в data/silence (ниво {rms_dbfs(x):.0f} dBFS)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", choices=CLASSES)
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--seconds", type=int, default=60, help="само за silence")
    ap.add_argument("--auto", action="store_true", help="без Enter между примерите")
    ap.add_argument("--mic", default=None, help="номер или част от името на микрофона")
    args = ap.parse_args()
    mic = pick_mic(args.mic)
    sd.default.device = (mic, sd.default.device[1])
    print(f"Микрофон: {sd.query_devices(mic, 'input')['name']}")
    if args.label == "silence":
        record_silence(args.seconds)
    else:
        record_words(args.label, args.count, args.auto)


if __name__ == "__main__":
    main()
