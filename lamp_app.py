"""Гласова лампа: слуша микрофона и управлява дигитална лампа на екрана.

    python lamp_app.py
    python lamp_app.py --threshold 0.85 --mic 2     # друг праг / микрофон
    python lamp_app.py --list-mics

Кажете „light“ -> лампата светва, „dark“ -> изгасва. Всичко друго се игнорира.
Клавиши: L / D – ръчно светване/гасене (за тест), Esc – изход.
"""
import argparse
import collections
import json
import threading
import time

import numpy as np
import pygame
import sounddevice as sd
import torch

from audio_features import log_mel, pick_mic, rms_dbfs, save_wav
from config import CHECKPOINT, CLASSES, CLIP_SAMPLES, ROOT, SAMPLE_RATE
from model import load_model

W, H = 520, 700
BG = (18, 20, 28)
TEXT = (220, 222, 230)
MUTED = (130, 134, 150)
WARM = (255, 214, 110)
CLASS_COLORS = {"light": (255, 200, 80), "dark": (120, 140, 255),
                "unknown": (170, 170, 180), "silence": (90, 95, 110)}


class Microphone:
    """Пръстеновиден буфер с последните 2 секунди звук."""

    def __init__(self, device=None):
        self.buf = np.zeros(2 * CLIP_SAMPLES, dtype=np.float32)
        self.lock = threading.Lock()
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                     blocksize=SAMPLE_RATE // 20, device=device,
                                     callback=self._callback)

    def _callback(self, indata, frames, time_info, status):
        x = indata[:, 0]
        with self.lock:
            self.buf = np.concatenate([self.buf[len(x):], x])

    def window(self) -> np.ndarray:
        """Последната 1 секунда (за разпознаване)."""
        return self.recent(1.0)

    def recent(self, seconds: float) -> np.ndarray:
        n = int(seconds * SAMPLE_RATE)
        with self.lock:
            return self.buf[-n:].copy()




class Detector:
    """SNN + правила за решение (усредняване, праг, пауза след команда)."""

    def __init__(self, model, threshold, gate_db, cooldown=1.2, confirm=2):
        self.model, self.threshold, self.gate_db, self.cooldown = model, threshold, gate_db, cooldown
        self.history = collections.deque(maxlen=3)
        self.last_trigger = 0.0
        self.armed = True
        self.confirm, self.run, self.run_label = confirm, 0, None
        self.probs = np.array([0, 0, 0, 1.0])
        self.raw = self.probs
        self.level_db = -100.0
        self.spike_rate = 0.0

    @torch.no_grad()
    def step(self, x: np.ndarray):
        self.level_db = rms_dbfs(x)
        if self.level_db < self.gate_db:                 # твърде тихо -> тишина
            probs = np.array([0, 0, 0, 1.0])
            self.spike_rate = 0.0
        else:
            logits, spikes = self.model(torch.from_numpy(log_mel(x))[None], return_spikes=True)
            probs = logits.softmax(1)[0].numpy()
            self.spike_rate = float(spikes["layer2"].mean())
        self.raw = probs
        self.history.append(probs)
        self.probs = np.mean(self.history, axis=0)

        best = int(self.probs.argmax())
        is_command = CLASSES[best] in ("light", "dark") and self.probs[best] >= self.threshold
        if not self.armed:          # след команда: чака тишина/друга дума (една дума = една команда)
            if not is_command and CLASSES[best] in ("silence", "unknown"):
                self.armed = True
            return None
        if time.time() - self.last_trigger < self.cooldown:
            return None
        # командата трябва да се потвърди в `confirm` поредни момента
        if is_command:
            self.run = self.run + 1 if self.run_label == best else 1
            self.run_label = best
        else:
            self.run, self.run_label = 0, None
        if is_command and self.run >= self.confirm:
            self.run, self.run_label = 0, None
            self.last_trigger = time.time()
            self.history.clear()
            self.armed = False
            return CLASSES[best]
        return None


STATE_FILE = ROOT / "lamp_state.json"


def load_state() -> bool:
    try:
        return bool(json.loads(STATE_FILE.read_text())["on"])
    except (OSError, ValueError, KeyError):
        return False


def save_state(on: bool) -> None:
    STATE_FILE.write_text(json.dumps({"on": on}))


_GLOW_CACHE = {}


def radial_glow(radius: int, color, strength: float = 1.0) -> pygame.Surface:
    """Кръгъл ореол с плавно затихваща прозрачност (изчислява се веднъж)."""
    key = (radius, color, strength)
    if key not in _GLOW_CACHE:
        surf = pygame.Surface((2 * radius, 2 * radius), pygame.SRCALPHA)
        surf.fill((*color, 0))
        yy, xx = np.mgrid[-radius:radius, -radius:radius]
        d = np.sqrt(xx ** 2 + yy ** 2) / radius
        alpha = np.clip(1 - d, 0, 1) ** 2 * 255 * strength
        pygame.surfarray.pixels_alpha(surf)[:] = alpha.T.astype(np.uint8)
        _GLOW_CACHE[key] = surf
    return _GLOW_CACHE[key]


def draw_lamp(screen, on: bool, glow: float):
    cx, top = W // 2, 0
    shade_y, bulb_y = 190, 250
    # светлинен конус и ореол
    if glow > 0.01:
        cone = pygame.Surface((W, H), pygame.SRCALPHA)
        pygame.draw.polygon(cone, (*WARM, 40), [(cx - 70, shade_y + 40), (cx + 70, shade_y + 40),
                                                (cx + 230, H - 170), (cx - 230, H - 170)])
        cone.set_alpha(int(255 * glow))
        screen.blit(cone, (0, 0))
        halo = radial_glow(190, WARM, 0.55)
        halo.set_alpha(int(255 * glow))
        screen.blit(halo, (cx - 190, bulb_y - 190))
    # кабел и абажур
    pygame.draw.line(screen, (90, 92, 104), (cx, top), (cx, shade_y - 60), 4)
    shade = [(cx - 30, shade_y - 60), (cx + 30, shade_y - 60), (cx + 95, shade_y + 40), (cx - 95, shade_y + 40)]
    pygame.draw.polygon(screen, (60, 64, 80) if not on else (90, 80, 60), shade)
    pygame.draw.polygon(screen, (110, 114, 130), shade, 2)
    # крушка
    bulb_col = tuple(int(70 + (c - 70) * glow) for c in (255, 236, 170))
    pygame.draw.circle(screen, bulb_col, (cx, bulb_y), 38)
    pygame.draw.circle(screen, (120, 120, 130), (cx, bulb_y), 38, 2)
    # „пода“ под лампата
    floor = tuple(int(30 + (w - 30) * 0.45 * glow) for w in WARM)
    pygame.draw.ellipse(screen, floor, (cx - 200, H - 190, 400, 40))


def draw_panel(screen, fonts, det: Detector, status: str, last_event: str):
    big, small = fonts
    y = H - 140
    screen.blit(big.render(status, True, TEXT), (24, 24))
    screen.blit(small.render(last_event, True, MUTED), (24, 62))
    # вероятности по класове
    for i, c in enumerate(CLASSES):
        yy = y + i * 24
        screen.blit(small.render(c, True, TEXT), (24, yy))
        pygame.draw.rect(screen, (40, 43, 55), (110, yy + 4, 260, 14), border_radius=4)
        pygame.draw.rect(screen, CLASS_COLORS[c], (110, yy + 4, int(260 * det.probs[i]), 14), border_radius=4)
        screen.blit(small.render(f"{det.probs[i]:.2f}", True, MUTED), (378, yy))
    # ниво на микрофона и спайкова активност
    lvl = np.clip((det.level_db + 70) / 70, 0, 1)
    screen.blit(small.render("мик.", True, MUTED), (430, y))
    pygame.draw.rect(screen, (40, 43, 55), (440, y + 24, 16, 70))
    pygame.draw.rect(screen, (90, 200, 120), (440, y + 24 + int(70 * (1 - lvl)), 16, int(70 * lvl)))
    screen.blit(small.render(f"спайкове {det.spike_rate:.2f}", True, MUTED), (330, H - 34))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.9, help="минимална вероятност за команда")
    ap.add_argument("--gate-db", type=float, default=-50, help="под това ниво = тишина")
    ap.add_argument("--mic", default=None,
                    help="номер или част от името на микрофона, напр. \"MacBook\" (виж --list-mics)")
    ap.add_argument("--list-mics", action="store_true")
    ap.add_argument("--debug", action="store_true",
                    help="печата ниво/вероятности и записва чутата реч в captures/")
    args = ap.parse_args()
    if args.list_mics:
        print(sd.query_devices())
        return

    model = load_model(CHECKPOINT)
    det = Detector(model, args.threshold, args.gate_db)
    mic_id = pick_mic(args.mic)
    mic = Microphone(mic_id)
    print(f"Микрофон: {sd.query_devices(mic_id, 'input')['name']}", flush=True)

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("SNN гласова лампа")
    fonts = (pygame.font.SysFont("arial", 28, bold=True), pygame.font.SysFont("arial", 18))
    clock = pygame.time.Clock()

    lamp_on = load_state()                    # лампата помни състоянието си между пусканията
    glow = 1.0 if lamp_on else 0.0
    last_event = "Кажете „light“ или „dark“"
    next_infer = 0.0
    best_level, best_win, quiet_steps, next_level_print = -200.0, None, 0, 0.0
    mic.stream.start()
    try:
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_l:
                    lamp_on, last_event = True, "Ръчно: включена"
                    save_state(lamp_on)
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_d:
                    lamp_on, last_event = False, "Ръчно: изключена"
                    save_state(lamp_on)

            now = time.time()
            if now >= next_infer:                       # анализ на всеки 100 ms
                next_infer = now + 0.1
                win = mic.window()
                cmd = det.step(win)
                if args.debug:
                    if det.level_db >= args.gate_db:
                        print(f"{time.strftime('%H:%M:%S')} {det.level_db:6.1f} dB  " +
                              "  ".join(f"{c}={p:.2f}" for c, p in zip(CLASSES, det.raw)) +
                              f"   | средно {CLASSES[int(det.probs.argmax())]}={det.probs.max():.2f}",
                              flush=True)
                        if det.level_db > best_level:          # най-силният прозорец от фразата
                            best_level, best_win, quiet_steps = det.level_db, win, 0
                    elif best_win is not None:
                        quiet_steps += 1
                        if quiet_steps >= 3:                  # фразата свърши -> запис
                            path = ROOT / "captures" / f"cap_{time.strftime('%H%M%S')}.wav"
                            save_wav(path, best_win)
                            print(f"-- записано {path.name} (пик {best_level:.0f} dB)", flush=True)
                            best_level, best_win = -200.0, None
                    if time.time() >= next_level_print:       # пулс на микрофона всяка секунда
                        next_level_print = time.time() + 1.0
                        print(f"   ниво {det.level_db:6.1f} dB", flush=True)
                if cmd is not None:
                    # „light“ включва и лампата остава включена, докато не чуе „dark“
                    want_on = cmd == "light"
                    stamp = time.strftime("%H:%M:%S")
                    if want_on == lamp_on:
                        last_event = f"Чух „{cmd}“ – лампата вече е {'включена' if lamp_on else 'изключена'} ({stamp})"
                    else:
                        lamp_on = want_on
                        save_state(lamp_on)
                        last_event = f"Чух „{cmd}“ – {'ВКЛЮЧВАМ' if lamp_on else 'ИЗКЛЮЧВАМ'} ({stamp})"
                    print(last_event, flush=True)

            glow += ((1.0 if lamp_on else 0.0) - glow) * 0.15   # плавен преход
            screen.fill(tuple(int(c + 18 * glow) for c in BG))
            draw_lamp(screen, lamp_on, glow)
            draw_panel(screen, fonts, det, "ВКЛЮЧЕНА" if lamp_on else "ИЗКЛЮЧЕНА", last_event)
            pygame.display.flip()
            clock.tick(60)
    finally:
        mic.stream.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
