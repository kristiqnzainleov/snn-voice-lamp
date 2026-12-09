"""Изнася обучения SNN модел за браузъра: web/model.json (описание) + web/model.bin (float32).

    python web/export_weights.py

BatchNorm слоевете (режим eval) се вграждат в предходните Linear слоеве.
Записват се и mel филтрите, прозорецът и нормализацията на признаците,
за да е обработката на звука в JavaScript същата като в Python.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import audio_features as af  # noqa: E402
from config import (CHECKPOINT, CLASSES, FRAMES_PER_STEP, HOP_LENGTH, N_FFT,  # noqa: E402
                    N_MELS, SAMPLE_RATE, WIN_LENGTH)
from model import load_model  # noqa: E402

OUT = Path(__file__).resolve().parent


def fold_bn(lin: torch.nn.Linear, bn: torch.nn.BatchNorm1d):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = lin.weight * scale[:, None]
    b = (lin.bias - bn.running_mean) * scale + bn.bias
    return w.detach().numpy(), b.detach().numpy()


def main():
    m = load_model(CHECKPOINT)
    w1, b1 = fold_bn(m.syn1[0], m.syn1[1])
    w2, b2 = fold_bn(m.syn2[0], m.syn2[1])
    tensors = {
        "w1": w1, "b1": b1, "w2": w2, "b2": b2,
        "rec2": m.rec2.weight.detach().numpy(),
        "wo": m.fc_out.weight.detach().numpy(), "bo": m.fc_out.bias.detach().numpy(),
        "feat_mean": m.feat_mean.numpy(), "feat_std": m.feat_std.numpy(),
        "mel_fb": af._MEL_FB.astype(np.float32), "window": af._WINDOW.astype(np.float32),
    }
    meta = {
        "classes": CLASSES, "sample_rate": SAMPLE_RATE, "n_fft": N_FFT, "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH, "n_mels": N_MELS, "frames_per_step": FRAMES_PER_STEP,
        "n_frames": af.N_FRAMES,
        # 1/tau = sigmoid(w) за всеки PLIF слой
        "decay1": float(torch.sigmoid(m.lif1.w.detach())), "decay2": float(torch.sigmoid(m.lif2.w.detach())),
        "v_threshold": float(m.lif1.v_threshold), "tensors": {},
    }
    blob, offset = [], 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype="<f4")
        meta["tensors"][name] = {"shape": list(arr.shape), "offset": offset}
        blob.append(arr.tobytes())
        offset += arr.size
    (OUT / "model.bin").write_bytes(b"".join(blob))
    (OUT / "model.json").write_text(json.dumps(meta, indent=1))
    print(f"model.bin: {offset} числа ({offset * 4 / 1024:.0f} KB); "
          f"tau1={1 / meta['decay1']:.2f} tau2={1 / meta['decay2']:.2f}")


if __name__ == "__main__":
    main()
