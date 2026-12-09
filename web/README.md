---
title: SNN Voice Lamp
emoji: 💡
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Spiking neural network voice lamp that runs in the browser
---

# SNN гласова лампа

Кажете **light** – лампата светва; **dark** – изгасва. Всичко друго се игнорира.

Разпознаването се прави от спайкова невронна мрежа (SNN), обучена със
[SpikingJelly](https://github.com/fangwei123456/spikingjelly) и пренесена на чист
JavaScript (`snn.js`): log-mel признаци → 49 времеви стъпки → два слоя
Parametric LIF неврони (вторият рекурентен) → 4 класа
(`light`, `dark`, `unknown`, `silence`). Всичко върви в браузъра; звукът не се
изпраща никъде.

Моделът е обучен основно на един глас и синтетична реч, затова с други гласове
може да е по-несигурен.

Код: https://github.com/kristiqnzainleov/snn-voice-lamp
