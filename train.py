#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, json, math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# プロジェクト内モジュール
from datasets.flow_gaze_dataset import FlowGazeDataset
from models.flow_gru import FlowGRURegressor

# 画像描画（非対話バックエンド）
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# YAML読み込み（無ければJSONを試す）
try:
    import yaml
except Exception:
    yaml = None


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="scripts/hparams.yaml", help="ハイパーパラ設定ファイル (YAML/JSON)")
    # 必要ならCLIで上書き可能
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--accum-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--dilation", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--emb-dim", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--train-index", type=str, default=None)
    ap.add_argument("--val-index", type=str, default=None)
    ap.add_argument("--flow-dir", type=str, default=None)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)

    # 再開関連
    ap.add_argument("--resume-epoch", type=int, default=None,
                    help="指定エポックの ckpt_epoch_XXX.pt から再開（outdir 参照）")
    ap.add_argument("--resume-path", type=str, default=None,
                    help="チェックポイントファイルへのフルパスを直接指定する場合")
    ap.add_argument("--auto-resume", action="store_true", help="outdir 内の最新ckptから自動再開")
    return ap.parse_args()


def load_config(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    if p.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise RuntimeError("PyYAML が必要です。pip install pyyaml")
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    else:
        # JSONも許容
        return json.loads(p.read_text(encoding="utf-8"))


def override(cfg: dict, args: argparse.Namespace) -> dict:
    # CLIで指定されたものだけ上書き
    def upd(key, argname=None):
        k = argname or key
        v = getattr(args, k, None)
        if v is not None:
            cfg[key] = v
    for k in ["epochs","batch_size","accum_steps","lr","weight_decay","K","dilation",
              "num_workers","emb_dim","hidden","num_layers","dropout","train_index",
              "val_index","flow_dir","outdir","seed"]:
        # argparseの引数名はemb-dimのようにハイフン→アンダースコア変換される
        argname = k.replace("_","-") if hasattr(args, k.replace("_","-")) else k
        upd(k, k if hasattr(args, k) else None)
    return cfg


def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    # DataLoaderの再現性（必要なら）
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True  # 速度優先


def make_loader(csv, flow_dir, K, dilation, bs, nw, shuffle):
    ds = FlowGazeDataset(index_csv=csv, flow_dir=flow_dir, K=K, dilation=dilation,
                         use_mmap=True, drop_invalid=True, weight_with_mag=True, mag_clip=3.0)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw,
                      pin_memory=True, drop_last=shuffle, persistent_workers=(nw>0))


def save_ckpt(path: Path, model, opt, scaler, epoch: int, cfg: dict, history: dict, best_val: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "config": cfg,
        "history": history,
        "best_val": best_val
    }, path)


def find_latest_ckpt(outdir: Path) -> Path | None:
    cks = sorted(outdir.glob("ckpt_epoch_*.pt"))
    return cks[-1] if cks else None


def plot_losses(history: dict, outdir: Path):
    tr = history.get("train", [])
    va = history.get("val", [])
    xs = list(range(1, max(len(tr), len(va))+1))
    plt.figure(figsize=(6,4))
    if tr:
        plt.plot(xs[:len(tr)], tr, label="train")
    if va:
        plt.plot(xs[:len(va)], va, label="val")
    plt.xlabel("epoch")
    plt.ylabel("SmoothL1 loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir/"loss_plot.png")
    plt.close()


def run_epoch(model, loader, opt, scaler, device, train=True, accum_steps=1):
    model.train(train)
    loss_fn = torch.nn.SmoothL1Loss(reduction="none")
    total, n = 0.0, 0
    if train:
        opt.zero_grad(set_to_none=True)
    it = tqdm(loader, desc="train" if train else "val") if tqdm else loader
    for i, batch in enumerate(it):
        # x = torch.from_numpy(batch["flow"]).to(device)            # (B,K,2,H,W)
        # y = torch.from_numpy(batch["target"]).to(device)          # (B,2)
        # w = torch.as_tensor(batch["weight"], device=device)       # (B,)

        def _to_device(obj):
            if isinstance(obj, torch.Tensor):
                return obj.to(device, non_blocking=True)
            return torch.as_tensor(obj, device=device)
        
        x = _to_device(batch["flow"])     # (B,K,2,H,W)
        y = _to_device(batch["target"])   # (B,2)
        w = _to_device(batch["weight"])   # (B,)

        with autocast(enabled=torch.cuda.is_available()):
            yhat = model(x)
            loss_vec = loss_fn(yhat, y).mean(dim=1)   # (B,)
            loss = (loss_vec * w).mean() / accum_steps  # 累積対応で割る

        if train:
            scaler.scale(loss).backward()
            if (i+1) % accum_steps == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

        total += float(loss.detach().cpu()) * accum_steps
        n += 1
    # 累積の割戻し済み
    return total / max(1, n)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = override(cfg, args)

    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}")
    outdir = Path(cfg["outdir"]); outdir.mkdir(parents=True, exist_ok=True)

    # データは train_index / val_index を使う（固定CSVなので再実行でも同じ分割）
    train_loader = make_loader(cfg["train_index"], cfg["flow_dir"], int(cfg["K"]), int(cfg["dilation"]),
                               int(cfg["batch_size"]), int(cfg["num_workers"]), shuffle=True)
    val_loader = make_loader(cfg["val_index"], cfg["flow_dir"], int(cfg["K"]), int(cfg["dilation"]),
                             int(cfg["batch_size"]), int(cfg["num_workers"]), shuffle=False)

    model = FlowGRURegressor(
        emb_dim=int(cfg["emb_dim"]),
        hidden=int(cfg["hidden"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
    ).to(device)

    opt = AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scaler = GradScaler(enabled=torch.cuda.is_available())

    # 既存履歴のロード／再開
    history_path = outdir / "history.json"
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            history = {"train": [], "val": []}
    else:
        history = {"train": [], "val": []}
    best_val = float("inf")
    start_epoch = 1

    # 再開指定の解決
    ckpt_path = None
    if args.resume_path:
        ckpt_path = Path(args.resume_path)
    elif args.resume_epoch is not None:
        ckpt_path = outdir / f"ckpt_epoch_{int(args.resume_epoch):03d}.pt"
    elif args.auto_resume:
        ckpt_path = find_latest_ckpt(outdir)

    if ckpt_path and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        try:
            opt.load_state_dict(ckpt["opt"])
            scaler.load_state_dict(ckpt.get("scaler", {}))
        except Exception:
            pass
        if "history" in ckpt and ckpt["history"]:
            history = ckpt["history"]
        best_val = float(ckpt.get("best_val", best_val))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"[RESUME] from {ckpt_path} (next epoch {start_epoch})")

    epochs = int(cfg["epochs"])
    accum_steps = int(cfg.get("accum_steps", 1))

    # 1エポック前にプロット更新（再開時に既存履歴でプロットを復元）
    plot_losses(history, outdir)
    (outdir/"train_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    for ep in range(start_epoch, epochs + 1):
        tr = run_epoch(model, train_loader, opt, scaler, device, train=True, accum_steps=accum_steps)
        va = run_epoch(model, val_loader, opt, scaler, device, train=False, accum_steps=1)

        history["train"].append(tr)
        history["val"].append(va)

        # ログ保存＆プロット
        history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        plot_losses(history, outdir)

        print(f"[{ep:03d}] train {tr:.4f} | val {va:.4f} | best {min(best_val, va):.4f}")

        # 各エポックのckpt保存
        save_ckpt(outdir / f"ckpt_epoch_{ep:03d}.pt", model, opt, scaler, ep, cfg, history, min(best_val, va))

        # ベストも更新
        if va < best_val:
            best_val = va
            save_ckpt(outdir / "best.pt", model, opt, scaler, ep, cfg, history, best_val)

    # 最終スナップショット（モデル重みのみ）
    torch.save(model.state_dict(), outdir / "last_model.pt")
    print(f"[DONE] best_val={best_val:.4f}  saved to {outdir}")


if __name__ == "__main__":
    main()
