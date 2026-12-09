"""Обучение на SNN модела.

    python train.py                 # по подразбиране 40 епохи
    python train.py --epochs 60 --hidden 256
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import CHECKPOINT, CLASSES, N_MELS
from dataset import KWSDataset, list_files, split
from model import SpikingKWS


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2**32)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    conf = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    rate = []
    for x, y in loader:
        logits, spikes = model(x.to(device), return_spikes=True)
        pred = logits.argmax(1).cpu()
        for t, p in zip(y.tolist(), pred.tolist()):
            conf[t, p] += 1
        rate.append(spikes["layer2"].mean().item())
    return conf, float(np.mean(rate))


def print_confusion(conf):
    print("        " + " ".join(f"{c[:7]:>8s}" for c in CLASSES) + "   <- предсказано")
    for i, c in enumerate(CLASSES):
        print(f"{c:>7s} " + " ".join(f"{v:8d}" for v in conf[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="процеси за зареждане на данни")
    ap.add_argument("--own-weight", type=float, default=8.0,
                    help="колко пъти по-често да се показват вашите записи (rec_*)")
    ap.add_argument("--unknown-weight", type=float, default=2.0,
                    help="колко пъти по-често да се показва класът unknown (по-малко фалшиви команди)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    files, labels = list_files()
    if not files:
        raise SystemExit("Няма данни. Пуснете make_tts_dataset.py и/или record.py.")
    train_items, val_items = split(files, labels, seed=args.seed)
    for i, c in enumerate(CLASSES):
        n_tr = sum(y == i for _, y in train_items)
        n_va = sum(y == i for _, y in val_items)
        print(f"{c:8s} train={n_tr:5d}  val={n_va:4d}")

    print("Зареждане на аудио ...")
    noise_pool = [KWSDataset([it], augment=False).waves[0]
                  for it in train_items if CLASSES[it[1]] == "silence"]
    train_ds = KWSDataset(train_items, augment=True, noise_pool=noise_pool)
    val_ds = KWSDataset(val_items, augment=False)

    # балансирано теглене: всеки клас е еднакво често, а unknown – unknown_weight пъти по-често
    counts = np.bincount(train_ds.labels, minlength=len(CLASSES))
    class_w = np.ones(len(CLASSES))
    class_w[CLASSES.index("unknown")] = args.unknown_weight
    weights = [class_w[y] / counts[y] for y in train_ds.labels]
    # вашите записи (rec_*) са малко -> показват се own_weight пъти по-често от синтетичните
    weights = [w * (args.own_weight if f.name.startswith("rec_") else 1.0)
               for w, (f, _) in zip(weights, train_items)]
    n_own = sum(f.name.startswith("rec_") for f, _ in train_items)
    print(f"Собствени записи в обучението: {n_own} (тегло x{args.own_weight})")
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    # всеки worker получава собствен numpy seed, иначе аугментациите се повтарят
    train_dl = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, drop_last=True,
                          num_workers=args.workers, persistent_workers=args.workers > 0,
                          worker_init_fn=seed_worker)
    val_dl = DataLoader(val_ds, batch_size=256)

    model = SpikingKWS(hidden=args.hidden).to(device)
    # нормализация на признаците по обучаващото множество (без аугментация)
    feats = torch.stack([KWSDataset([it], augment=False)[0][0] for it in train_items[::3]])
    model.feat_mean.copy_(feats.reshape(-1, N_MELS).mean(0))
    model.feat_std.copy_(feats.reshape(-1, N_MELS).std(0) + 1e-5)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, correct, loss_sum = time.time(), 0, 0, 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)

        conf, spike_rate = evaluate(model, val_dl, device)
        # средна точност по класове (устойчива на дисбаланс)
        val_acc = float(np.mean(np.diag(conf) / np.maximum(conf.sum(1), 1)))
        print(f"епоха {epoch:3d}  loss {loss_sum / total:.3f}  train {correct / total:.3f}  "
              f"val {val_acc:.3f}  спайк-честота {spike_rate:.3f}  ({time.time() - t0:.0f}s)")
        if val_acc > best:
            best = val_acc
            torch.save({"state_dict": model.state_dict(),
                        "model_args": {"hidden": args.hidden},
                        "classes": CLASSES,
                        "val_acc": val_acc}, CHECKPOINT)

    print(f"\nНай-добра валидационна точност: {best:.3f}  ->  {CHECKPOINT}")
    from model import load_model
    conf, _ = evaluate(load_model(CHECKPOINT, device), val_dl, device)
    print_confusion(conf)


if __name__ == "__main__":
    main()
