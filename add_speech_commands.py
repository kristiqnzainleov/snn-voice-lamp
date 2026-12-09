"""Добавя истинска човешка реч от Google Speech Commands v0.02 (CC BY 4.0).

    python add_speech_commands.py --per-word 60

Сваля архива като поток (без да го пази на диска) и записва:
  * data/unknown/sc_<дума>_<файл>.wav – по --per-word клипа от всяка от 35-те думи
    (стотици различни хора; никоя от думите не е „light“ или „dark“);
  * data/silence/sc_noise_*.wav – 1-секундни парчета от фоновите шумове на набора.

Използва се при обучението в облака (hf_train.py); клиповете не се разпространяват.
Набор: Warden, P. (2018) „Speech Commands: A Dataset for Limited-Vocabulary
Speech Recognition“, https://arxiv.org/abs/1804.03209
"""
import argparse
import io
import re
import tarfile
import urllib.request
import wave
from collections import Counter

import numpy as np

from audio_features import fix_length, save_wav
from config import CLIP_SAMPLES, DATA_DIR, SAMPLE_RATE

URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
WORD_FILE = re.compile(r"^(?:\./)?([a-z]+)/([0-9a-f]+_nohash_\d+)\.wav$")
NOISE_FILE = re.compile(r"^(?:\./)?_background_noise_/([a-z_]+)\.wav$")
FORBIDDEN = {"light", "dark"}


def read_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
            raise ValueError("неочакван формат")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-word", type=int, default=60)
    ap.add_argument("--noise-clips", type=int, default=300)
    args = ap.parse_args()

    taken, noise_saved, n_seen = Counter(), 0, 0
    noise_per_file = args.noise_clips // 6 + 1
    print(f"Сваляне на {URL} (поток) ...", flush=True)
    with urllib.request.urlopen(URL) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            n_seen += 1
            m, nm = WORD_FILE.match(member.name), NOISE_FILE.match(member.name)
            if m and m.group(1) not in FORBIDDEN and taken[m.group(1)] < args.per_word:
                x = read_wav(tar.extractfile(member).read())
                save_wav(DATA_DIR / "unknown" / f"sc_{m.group(1)}_{m.group(2)}.wav", fix_length(x))
                taken[m.group(1)] += 1
            elif nm:
                x = read_wav(tar.extractfile(member).read())
                starts = np.linspace(0, len(x) - CLIP_SAMPLES, noise_per_file).astype(int)
                for i, s in enumerate(starts):
                    save_wav(DATA_DIR / "silence" / f"sc_noise_{nm.group(1)}_{i:03d}.wav",
                             x[s:s + CLIP_SAMPLES])
                    noise_saved += 1
    print(f"Прегледани файлове: {n_seen}")
    print(f"Думи ({len(taken)}): {sum(taken.values())} клипа -> data/unknown")
    print(f"Фонов шум: {noise_saved} клипа -> data/silence", flush=True)


if __name__ == "__main__":
    main()
