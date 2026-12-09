"""Класифициране на WAV файлове с обучения модел.

    python predict.py път/до/файл.wav [още.wav ...]
"""
import argparse

import torch

from audio_features import center_on_energy, load_wav, log_mel
from config import CHECKPOINT, CLASSES
from model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    args = ap.parse_args()
    model = load_model(CHECKPOINT)
    for path in args.wavs:
        x = center_on_energy(load_wav(path))
        with torch.no_grad():
            probs = model(torch.from_numpy(log_mel(x))[None]).softmax(1)[0]
        best = int(probs.argmax())
        detail = "  ".join(f"{c}={p:.2f}" for c, p in zip(CLASSES, probs.tolist()))
        print(f"{path}: {CLASSES[best]}  ({detail})")


if __name__ == "__main__":
    main()
