"""Dataset с аугментация (отместване, скорост, сила, добавен шум)."""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from audio_features import fix_length, load_wav, log_mel
from config import CLASSES, CLIP_SAMPLES, DATA_DIR


def list_files():
    files, labels = [], []
    for idx, name in enumerate(CLASSES):
        for p in sorted((DATA_DIR / name).rglob("*.wav")):
            files.append(p)
            labels.append(idx)
    return files, labels


def split(files, labels, val_ratio=0.15, seed=0):
    """Стратифицирано разделяне; записите rec_* (вашият глас) се делят отделно,
    така че да има от тях и във валидацията."""
    rng = random.Random(seed)
    groups = {}
    for f, y in zip(files, labels):
        groups.setdefault((y, f.name.startswith("rec_")), []).append((f, y))
    train, val = [], []
    for items in groups.values():
        rng.shuffle(items)
        k = max(1, int(len(items) * val_ratio)) if len(items) > 1 else 0
        val += items[:k]
        train += items[k:]
    return train, val


class KWSDataset(Dataset):
    def __init__(self, items, augment: bool, noise_pool=None):
        self.labels = [y for _, y in items]
        self.waves = [fix_length(load_wav(f)) if not augment else load_wav(f) for f, _ in items]
        self.augment = augment
        self.noise_pool = noise_pool or []

    def __len__(self):
        return len(self.waves)

    def _augment(self, x: np.ndarray, y: int) -> np.ndarray:
        rng = np.random
        if rng.rand() < 0.5:                                   # скорост / височина
            factor = rng.uniform(0.88, 1.12)
            n = int(len(x) / factor)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
        x = fix_length(x, CLIP_SAMPLES)
        shift = rng.randint(-2400, 2401)                       # ±150 ms
        x = np.roll(x, shift)
        if shift > 0:
            x[:shift] = 0
        elif shift < 0:
            x[shift:] = 0
        x = x * 10 ** (rng.uniform(-15, 6) / 20)               # сила на звука
        if self.noise_pool and rng.rand() < 0.8:               # фонов шум
            noise = self.noise_pool[rng.randint(len(self.noise_pool))]
            speech_rms = np.sqrt(np.mean(x ** 2)) + 1e-8
            noise_rms = np.sqrt(np.mean(noise ** 2)) + 1e-8
            if CLASSES[y] == "silence":
                gain = rng.uniform(0.3, 1.5)
            else:
                snr_db = rng.uniform(5, 30)
                gain = speech_rms / noise_rms / 10 ** (snr_db / 20)
            x = x + noise * gain
        return np.clip(x, -1, 1).astype(np.float32)

    def __getitem__(self, i):
        x, y = self.waves[i], self.labels[i]
        if self.augment:
            x = self._augment(x, y)
        return torch.from_numpy(log_mel(x)), y
