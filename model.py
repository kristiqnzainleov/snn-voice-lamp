"""Спайкова невронна мрежа (SNN) за разпознаване на ключови думи, със SpikingJelly.

Идея: аудио кадрите на log-mel спектрограмата се подават последователно като
времеви стъпки на SNN. Мрежата „слуша“ стъпка по стъпка, а неврони
Leaky Integrate-and-Fire натрупват потенциал и изпращат спайкове.

    log-mel [B, 98, 40]
      -> групиране по 2 кадъра: T = 49 стъпки x 80 входа
      -> Linear + BatchNorm -> PLIF неврони (спайкове)          слой 1
      -> Linear + BatchNorm + рекурентна връзка -> PLIF          слой 2
      -> Linear -> средно по времето -> logits за 4 класа        изход

Обучението е с surrogate gradient (ATan) – стандартният подход в SpikingJelly.
"""
import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer, neuron, surrogate

from config import CLASSES, FRAMES_PER_STEP, N_MELS


def _plif(step_mode: str) -> neuron.ParametricLIFNode:
    # PLIF: LIF неврон с обучаема времева константа tau
    return neuron.ParametricLIFNode(
        init_tau=2.0,
        surrogate_function=surrogate.ATan(),
        detach_reset=True,
        step_mode=step_mode,
    )


class SpikingKWS(nn.Module):
    def __init__(self, hidden: int = 256, n_classes: int = len(CLASSES), dropout: float = 0.2):
        super().__init__()
        n_in = N_MELS * FRAMES_PER_STEP
        self.hidden = hidden

        # нормализация на входа (изчислява се от обучаващите данни)
        self.register_buffer("feat_mean", torch.zeros(N_MELS))
        self.register_buffer("feat_std", torch.ones(N_MELS))

        # слой 1: feed-forward спайков слой (multi-step: обработва всички T наведнъж;
        # SeqToANNContainer слива [T, B] в една ос за Linear + BatchNorm)
        self.syn1 = layer.SeqToANNContainer(nn.Linear(n_in, hidden), nn.BatchNorm1d(hidden))
        self.lif1 = _plif("m")
        self.drop1 = layer.Dropout(dropout, step_mode="m")

        # слой 2: рекурентен спайков слой (спайковете от t-1 се връщат на вход в t)
        self.syn2 = layer.SeqToANNContainer(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden))
        self.rec2 = nn.Linear(hidden, hidden, bias=False)
        self.lif2 = _plif("s")
        self.drop2 = layer.Dropout(dropout, step_mode="m")

        # изходен (readout) слой
        self.fc_out = layer.Linear(hidden, n_classes, step_mode="m")

    def forward(self, feats: torch.Tensor, return_spikes: bool = False):
        """feats: [B, кадри, N_MELS] log-mel. Връща logits [B, n_classes]."""
        functional.reset_net(self)  # нулира мембранните потенциали за новия пример

        b, f, m = feats.shape
        x = (feats - self.feat_mean) / self.feat_std
        t = f // FRAMES_PER_STEP
        x = x[:, : t * FRAMES_PER_STEP].reshape(b, t, m * FRAMES_PER_STEP)
        x = x.transpose(0, 1).contiguous()          # [T, B, входове]

        s1 = self.drop1(self.lif1(self.syn1(x)))               # [T, B, H] спайкове

        h2 = self.syn2(s1)                          # [T, B, H] ток
        s_prev = torch.zeros(b, self.hidden, device=x.device, dtype=x.dtype)
        out = []
        for step in range(t):
            s_prev = self.lif2(h2[step] + self.rec2(s_prev))
            out.append(s_prev)
        s2 = self.drop2(torch.stack(out))                      # [T, B, H] спайкове

        logits = self.fc_out(s2).mean(dim=0)                   # rate-декодиране
        if return_spikes:
            return logits, {"layer1": s1, "layer2": s2}
        return logits


def load_model(path, device="cpu") -> SpikingKWS:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = SpikingKWS(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model
