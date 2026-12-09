---
title: SNN Voice Lamp
emoji: 💡
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
short_description: Spiking neural network (SpikingJelly) voice-controlled lamp
---

# SNN гласова лампа

Кажете **light** – лампата светва; **dark** – изгасва. Всичко друго се игнорира.

Разпознаването се прави от спайкова невронна мрежа (SNN) със
[SpikingJelly](https://github.com/fangwei123456/spikingjelly):
log-mel признаци → 49 времеви стъпки → два слоя Parametric LIF неврони
(вторият рекурентен) → 4 класа (`light`, `dark`, `unknown`, `silence`).

Моделът е обучен основно на един глас (на автора) и синтетична реч, затова
с други гласове може да е по-несигурен.
