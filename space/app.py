"""Уеб версия на гласовата лампа (Hugging Face Space, Gradio).

Говорете в микрофона на браузъра: SNN моделът (SpikingJelly) разпознава
„light“ / „dark“ / друга дума / тишина и лампата на страницата светва или изгасва.
"""
import numpy as np
import torch
import gradio as gr

from audio_features import log_mel, resample, rms_dbfs
from config import CLASSES, CLIP_SAMPLES, SAMPLE_RATE
from model import load_model

MODEL = load_model("checkpoints/snn_kws.pt")
THRESHOLD = 0.8
GATE_DB = -50.0


def to_mono_float(audio):
    sr, x = audio
    x = np.asarray(x)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return resample(x, sr, SAMPLE_RATE)


@torch.no_grad()
def classify(x: np.ndarray):
    """Плъзгащ се 1 s прозорец през записа; връща най-уверения резултат."""
    if len(x) < CLIP_SAMPLES:
        x = np.pad(x, (0, CLIP_SAMPLES - len(x)))
    starts = range(0, len(x) - CLIP_SAMPLES + 1, SAMPLE_RATE // 10)
    windows = [x[s:s + CLIP_SAMPLES] for s in starts]
    loud = [w for w in windows if rms_dbfs(w) >= GATE_DB]
    if not loud:
        return np.array([0, 0, 0, 1.0])
    feats = torch.stack([torch.from_numpy(log_mel(w)) for w in loud])
    probs = MODEL(feats).softmax(1).numpy()
    # като настолната лампа: средно по 3 съседни прозореца (100 ms стъпка)
    if len(probs) >= 3:
        probs = np.stack([probs[i:i + 3].mean(0) for i in range(len(probs) - 2)])
    kw = probs[:, :2].max(1)                    # най-силният момент за light/dark
    best = int(kw.argmax())
    if kw[best] >= THRESHOLD:
        return probs[best]
    return probs.mean(0)


def lamp_html(on: bool, note: str) -> str:
    bulb = "#ffe9a8" if on else "#4a4d57"
    glow = ("filter: drop-shadow(0 0 40px #ffd66e) drop-shadow(0 0 90px #ffb43c);" if on else "")
    bg = "#2a2618" if on else "#14161c"
    cone = ('<polygon points="130,150 190,150 300,330 20,330" fill="#ffd66e" opacity="0.18"/>' if on else "")
    return f"""
<div style="background:{bg};border-radius:16px;padding:16px;text-align:center;transition:background .4s">
  <svg viewBox="0 0 320 340" width="280" style="{glow}">
    {cone}
    <line x1="160" y1="0" x2="160" y2="70" stroke="#777" stroke-width="4"/>
    <polygon points="135,70 185,70 235,150 85,150" fill="{'#6b5a3a' if on else '#3c4050'}" stroke="#888" stroke-width="2"/>
    <circle cx="160" cy="175" r="34" fill="{bulb}" stroke="#999" stroke-width="2"/>
  </svg>
  <div style="color:#eee;font:600 26px sans-serif;margin-top:6px">{'ВКЛЮЧЕНА' if on else 'ИЗКЛЮЧЕНА'}</div>
  <div style="color:#aaa;font:15px sans-serif;margin-top:4px">{note}</div>
</div>"""


def on_audio(audio, lamp_on):
    if audio is None:
        return lamp_html(lamp_on, "Запишете „light“ или „dark“"), {}, lamp_on
    probs = classify(to_mono_float(audio))
    label = CLASSES[int(probs.argmax())]
    if label in ("light", "dark") and probs.max() >= THRESHOLD:
        new_on = label == "light"
        note = (f"Чух „{label}“ – лампата вече е {'включена' if lamp_on else 'изключена'}"
                if new_on == lamp_on else f"Чух „{label}“ – {'ВКЛЮЧВАМ' if new_on else 'ИЗКЛЮЧВАМ'}")
        lamp_on = new_on
    elif label == "silence":
        note = "Не чух нищо – говорете по-близо до микрофона"
    else:
        note = "Друга дума – нищо не правя"
    return lamp_html(lamp_on, note), {c: float(p) for c, p in zip(CLASSES, probs)}, lamp_on


with gr.Blocks(title="SNN гласова лампа") as demo:
    gr.Markdown(
        "# SNN гласова лампа\n"
        "Кажете **light**, за да светне лампата, и **dark**, за да изгасне. "
        "Разпознаването се прави от спайкова невронна мрежа (LIF неврони, "
        "[SpikingJelly](https://github.com/fangwei123456/spikingjelly)).")
    state = gr.State(False)
    with gr.Row():
        with gr.Column():
            lamp = gr.HTML(lamp_html(False, "Запишете „light“ или „dark“"))
        with gr.Column():
            mic = gr.Audio(sources=["microphone"], type="numpy", label="Микрофон")
            scores = gr.Label(label="Вероятности (SNN)", num_top_classes=4)
    mic.change(on_audio, [mic, state], [lamp, scores, state])

if __name__ == "__main__":
    demo.launch()
