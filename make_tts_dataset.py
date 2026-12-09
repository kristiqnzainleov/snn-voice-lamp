"""Създава начален (bootstrap) набор от данни с вградения в macOS синтезатор `say`.

    python make_tts_dataset.py

Генерира data/light, data/dark, data/unknown (други думи, вкл. сходно звучащи)
и data/silence (синтетичен шум). След това е силно препоръчително да добавите
и записи на собствения си глас с record.py.
"""
import argparse
import random
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from audio_features import center_on_energy, load_wav, save_wav
from config import CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE

# „Странни“ гласове на macOS, които не звучат като човешка реч
NOVELTY = {"Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Wobble",
           "Good News", "Jester", "Organ", "Superstar", "Trinoids", "Zarvox"}

KEYWORDS = {"light": ["light", "Light.", "light!"],
            "dark": ["dark", "Dark.", "dark!"]}

# Други думи – особено сходно звучащи, за да не се задейства лампата погрешно
UNKNOWN_WORDS = [
    # близки до "light"
    "night", "right", "like", "lie", "bright", "flight", "life", "lime", "kite",
    "white", "line", "late", "let", "lot", "might", "slight", "fight", "bite",
    # близки до "dark"
    "dart", "park", "bark", "mark", "dock", "duck", "deck", "dog", "dirt", "car",
    "shark", "stark", "talk", "door", "dawn", "art",
    # общи думи / команди
    "lamp", "on", "off", "yes", "no", "stop", "go", "up", "down", "left",
    "hello", "music", "weather", "thank you", "okay", "house", "tree", "seven",
    "zero", "nine", "table", "window", "computer", "turn on", "switch",
    "what time is it", "good morning", "how are you",
]


def english_voices():
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    voices = []
    for line in out.splitlines():
        m = re.match(r"^(.+?)\s+(en_[A-Z]+)\s+#", line)
        if m and m.group(1).strip() not in NOVELTY:
            voices.append(m.group(1).strip())
    return sorted(set(voices))


def synth(text, voice, rate, out_path, tmpdir):
    tmp = Path(tmpdir) / (out_path.stem + ".wav")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(tmp),
                    "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}", text],
                   check=True, capture_output=True)
    x = load_wav(tmp)
    tmp.unlink(missing_ok=True)
    if np.abs(x).max() < 1e-3:
        return
    x = x / np.abs(x).max() * 0.7
    save_wav(out_path, center_on_energy(x, CLIP_SAMPLES))


def colored_noise(rng, kind):
    white = rng.standard_normal(CLIP_SAMPLES)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    f = np.arange(len(spec)) + 1
    spec /= np.sqrt(f) if kind == "pink" else f          # pink ~1/f, brown ~1/f^2
    return np.fft.irfft(spec, n=CLIP_SAMPLES)


def make_silence(n, rng):
    out = DATA_DIR / "silence"
    t = np.arange(CLIP_SAMPLES) / SAMPLE_RATE
    for i in range(n):
        kind = rng.choice(["white", "pink", "brown", "hum", "zero"])
        if kind == "zero":
            x = rng.standard_normal(CLIP_SAMPLES) * 1e-4
        elif kind == "hum":
            f0 = rng.choice([50, 60, 100, 120])
            x = np.sin(2 * np.pi * f0 * t) + 0.3 * colored_noise(rng, "pink")
        else:
            x = colored_noise(rng, kind)
        level_db = rng.uniform(-70, -25)                  # тих до умерен шум
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 10 ** (level_db / 20)
        save_wav(out / f"tts_noise_{i:04d}.wav", x.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=int, nargs="+", default=[130, 170, 210, 250])
    ap.add_argument("--silence", type=int, default=400, help="брой шумови примери")
    ap.add_argument("--unknown-per-voice", type=int, default=16,
                    help="колко случайни „други“ думи на глас и скорост")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    random.seed(0)

    voices = english_voices()
    print(f"Английски гласове: {len(voices)}")
    jobs = []
    for voice in voices:
        vid = re.sub(r"\W+", "_", voice).strip("_")
        for rate in args.rates:
            for label, texts in KEYWORDS.items():
                for k, text in enumerate(texts):
                    jobs.append((text, voice, rate, DATA_DIR / label / f"tts_{vid}_{rate}_{k}.wav"))
            for word in random.sample(UNKNOWN_WORDS, min(args.unknown_per_voice, len(UNKNOWN_WORDS))):
                wid = re.sub(r"\W+", "_", word)
                jobs.append((word, voice, rate, DATA_DIR / "unknown" / f"tts_{vid}_{rate}_{wid}.wav"))

    random.shuffle(jobs)
    print(f"Синтезиране на {len(jobs)} клипа ...")
    with tempfile.TemporaryDirectory() as tmpdir, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(synth, *job, tmpdir) for job in jobs]
        for i, fut in enumerate(futures, 1):
            fut.result()
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}")

    make_silence(args.silence, np.random.default_rng(0))
    for c in ["light", "dark", "unknown", "silence"]:
        print(f"{c:8s}: {len(list((DATA_DIR / c).glob('*.wav')))} файла")


if __name__ == "__main__":
    main()
