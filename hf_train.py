"""Обучение в облака с Hugging Face Jobs (GPU), без натоварване на вашия компютър.

    hf auth login                       # веднъж, с токен с право „write“
    python hf_train.py                  # качва код+данни, стартира обучението
    python hf_train.py --logs JOB_ID    # следене на лога
    python hf_train.py --fetch          # сваля готовия модел в checkpoints/

Код и данни се качват в частен dataset repo <потребител>/snn-voice-lamp,
а обученият модел – в частен model repo <потребител>/snn-voice-lamp-model.
Hugging Face Jobs се таксуват (t4-medium ≈ $0.60/час); изисква се PRO акаунт
или организация с добавен начин на плащане.
"""
import argparse

from huggingface_hub import HfApi, fetch_job_logs, get_token, hf_hub_download, run_job

from config import CHECKPOINT, ROOT

IMAGE = "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"


def repos(api):
    user = api.whoami()["name"]
    return f"{user}/snn-voice-lamp", f"{user}/snn-voice-lamp-model"


def launch(args):
    api = HfApi()
    data_repo, model_repo = repos(api)
    api.create_repo(data_repo, repo_type="dataset", private=True, exist_ok=True)
    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)

    print(f"Качване на код и данни в datasets/{data_repo} ...")
    # само файловете на проекта (без .venv и т.н.)
    code = [p.name for p in ROOT.glob("*.py")] + ["requirements.txt"]
    api.upload_folder(folder_path=str(ROOT), repo_id=data_repo, repo_type="dataset",
                      allow_patterns=code + ["data/**/*.wav"],
                      delete_patterns=["data/**/*.wav"],      # синхронизира изтрити файлове
                      commit_message="code + data for training")

    script = " && ".join([
        "pip install -q spikingjelly huggingface_hub numpy",
        f"hf download {data_repo} --repo-type dataset --local-dir /work --quiet",
        "cd /work",
        *([f"python -u add_speech_commands.py --per-word {args.speech_commands}"]
          if args.speech_commands > 0 else []),
        f"python -u train.py --device cuda --workers 6 --epochs {args.epochs} --hidden {args.hidden}",
        f"hf upload {model_repo} checkpoints/snn_kws.pt snn_kws.pt",
        "echo МОДЕЛЪТ_Е_КАЧЕН",
    ])
    job = run_job(image=IMAGE, command=["bash", "-c", script], flavor=args.flavor,
                  secrets={"HF_TOKEN": get_token()}, timeout=args.timeout)
    print(f"\nОбучението е стартирано на {args.flavor}.")
    print(f"  Job ID: {job.id}")
    print(f"  Страница: {job.url}")
    print(f"  Лог:      python hf_train.py --logs {job.id}")
    print(f"  После:    python hf_train.py --fetch")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flavor", default="t4-medium")
    ap.add_argument("--timeout", default="1h")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--speech-commands", type=int, default=0,
                    help="клипа на дума от Google Speech Commands за класа unknown (0 = без)")
    ap.add_argument("--logs", metavar="JOB_ID")
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()

    if args.logs:
        for line in fetch_job_logs(job_id=args.logs, follow=True):
            print(line)
    elif args.fetch:
        _, model_repo = repos(HfApi())
        path = hf_hub_download(model_repo, "snn_kws.pt", local_dir=str(CHECKPOINT.parent))
        print(f"Моделът е свален: {path}")
    else:
        launch(args)


if __name__ == "__main__":
    main()
