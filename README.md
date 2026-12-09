# Гласова лампа със SNN (SpikingJelly)

Дигитална лампа на екрана, управлявана с глас. Разпознаването се прави от
**спайкова невронна мрежа (SNN)**, реализирана със **SpikingJelly**.

| Клас      | Значение                | Действие          |
|-----------|-------------------------|-------------------|
| `light`   | думата „light“          | лампата светва    |
| `dark`    | думата „dark“           | лампата изгасва   |
| `unknown` | друга дума или говор    | нищо              |
| `silence` | тишина или фонов шум    | нищо              |

## Архитектура

```
микрофон 16 kHz ─► 1 s прозорец ─► log-mel (98 кадъра × 40 mel)
   ─► SNN, 49 времеви стъпки (2 кадъра = 1 стъпка, 80 входа)
        слой 1: Linear+BN ─► ParametricLIF неврони          (256)
        слой 2: Linear+BN + рекурентна връзка ─► PLIF         (256)
        изход:  Linear ─► средно по времето ─► 4 класа
   ─► решение: усредняване на 3 прозореца, праг 0.9, 2 поредни потвърждения, пауза 1.2 s
```

* Аудио кадрите се подават **последователно като времеви стъпки** на SNN;
  мембранните потенциали на LIF невроните натрупват информация във времето.
* Неврони: `spikingjelly.activation_based.neuron.ParametricLIFNode`
  (LIF с обучаема времева константа τ).
* Обучение: surrogate gradient (`surrogate.ATan`) + backprop through time.
* Multi-step режим (`step_mode="m"`) за слой 1 и стъпка по стъпка за
  рекурентния слой 2; `functional.reset_net` нулира състоянието между примерите.

## Файлове

| Файл                  | Какво прави |
|-----------------------|-------------|
| `config.py`           | настройки (честота, mel, класове) |
| `audio_features.py`   | WAV вход/изход, log-mel признаци |
| `model.py`            | SNN моделът (SpikingJelly) |
| `dataset.py`          | dataset + аугментация (отместване, скорост, сила, шум) |
| `make_tts_dataset.py` | начални данни с гласовете на macOS (`say`) |
| `record.py`           | запис на собствени примери от микрофона |
| `train.py`            | обучение, записва `checkpoints/snn_kws.pt` |
| `predict.py`          | класифициране на WAV файлове |
| `lamp_app.py`         | приложението с лампата (macOS/настолно, pygame) |
| `web/`                | уеб версия: SNN на чист JavaScript в браузъра (статичен HF Space) |
| `hf_train.py`         | обучение в облака с Hugging Face Jobs |

**Онлайн демо (работи в браузъра):** https://huggingface.co/spaces/Kirsko/snn-voice-lamp

Уеб версията (`web/`) не ползва Python сървър: `web/export_weights.py` изнася
теглата (BatchNorm е вграден в Linear), а `web/snn.js` изпълнява същата мрежа –
log-mel, Parametric LIF неврони, рекурентен слой – на JavaScript. Проверено срещу
PyTorch: същият отговор в 40/40 клипа, разлика във вероятностите < 1e-6.

## Данни в хранилището

* `data/*/rec_*.wav` – 80 записа на гласа на автора (по 20 на клас),
  `captures/` – клипове от тестове на лампата.
* Синтетичните клипове (`tts_*.wav`, ~2 900 бр.) **не са включени**
  (лиценз на гласовете на macOS) – генерират се с `python make_tts_dataset.py`.
* `checkpoints/snn_kws.pt` – обученият модел (валидационна точност 95.3%).

## Инсталация

```bash
cd ~/snn-voice-lamp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Стъпки

```bash
# 1) начални данни (синтетична реч от ~30 английски гласа + шум)
python make_tts_dataset.py

# 2) (силно препоръчително) вашият глас и вашата стая
python record.py light   --count 40
python record.py dark    --count 40
python record.py unknown --count 80     # кажете други думи; подсказките
                                        # включват сходни: night, right, park, dart…
python record.py silence --seconds 120  # тишина + обичайни шумове в стаята

# 3а) обучение локално
python train.py
# 3б) ...или в облака с Hugging Face Jobs (GPU, платено, ~$0.60/час)
hf auth login                 # веднъж, токен с право "write"
python hf_train.py            # качва код+данни в частно repo и стартира
python hf_train.py --logs ID  # лог на живо
python hf_train.py --fetch    # сваля checkpoints/snn_kws.pt

# 4) лампата
python lamp_app.py
```

При първото пускане macOS ще поиска достъп до микрофона за терминала/VS Code
(System Settings → Privacy & Security → Microphone).

## Настройка при грешни реакции

* Лампата реагира на други думи → запишете ги като `unknown`, обучете
  отново, или вдигнете прага: `python lamp_app.py --threshold 0.9`.
* Не реагира на командата → запишете още примери `light`/`dark`,
  или свалете прага до 0.7.
* Реагира на шум → `--gate-db -45` и още записи за `silence`.
* Друг микрофон → `python lamp_app.py --list-mics`, после `--mic N`.
  По подразбиране се избира вграденият микрофон на MacBook: Bluetooth
  слушалките в режим „разговор“ дават филтриран звук и моделът не ги разпознава.

Моделът, обучен само на синтетичен глас, работи, но е по-несигурен с жив
микрофон. Няколко десетки ваши записа на клас подобряват резултата значително.
