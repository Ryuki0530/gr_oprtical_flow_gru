#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optical Flowベース視線推定の推論・可視化・評価統合版。
緑=推論視線、赤=真値視線。
映像再生＋評価指標出力＋結果動画保存を同時に行う。
"""

import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
from pathlib import Path
from scipy import stats

# プロジェクトルートをimportパスに追加
sys.path.append(str(Path(__file__).resolve().parent.parent))
from models.flow_gru import FlowGRURegressor


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, required=True)
    ap.add_argument("--labels", type=str, required=True)
    ap.add_argument("--flow-dir", type=str, required=True)
    ap.add_argument("--video-id", type=str, default=None)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--dilation", type=int, default=1)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--display-scale", type=int, default=0)
    ap.add_argument("--write-out", type=str, default="outputs/demo_overlay.mp4")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--outdir", type=str, default="outputs")
    return ap.parse_args()


def load_labels(path_csv: Path):
    df = pd.read_csv(path_csv)
    ts_col = "canonical_timestamp_s" if "canonical_timestamp_s" in df.columns else (
        "component_timestamp_s" if "component_timestamp_s" in df.columns else None
    )
    if ts_col is None:
        raise ValueError("timestamp列が見つかりません（canonical_timestamp_s / component_timestamp_s）")
    for c in ["norm_pos_x", "norm_pos_y"]:
        if c not in df.columns:
            raise ValueError(f"CSVに {c} がありません: {path_csv}")

    ts = df[ts_col].to_numpy(dtype=np.float64)
    xy = df[["norm_pos_x", "norm_pos_y"]].to_numpy(dtype=np.float32)
    conf = df["confidence"].to_numpy(dtype=np.float32) if "confidence" in df.columns else np.ones(len(ts), np.float32)
    idx = np.argsort(ts)
    return ts[idx], xy[idx], conf[idx]


def nearest_label(flow_time: float, label_ts: np.ndarray, tol_s: float):
    import bisect
    pos = bisect.bisect_left(label_ts, flow_time)
    cand = []
    if pos < len(label_ts): cand.append(pos)
    if pos > 0: cand.append(pos - 1)
    if not cand: return -1
    dists = [abs(label_ts[i] - flow_time) for i in cand]
    i = cand[int(np.argmin(dists))]
    return i if dists[int(np.argmin(dists))] <= tol_s else -1


def draw_dot(frame, x_norm, y_norm, color, radius=6):
    h, w = frame.shape[:2]
    cx = int(np.clip(x_norm, 0.0, 1.0) * w + 0.5)
    cy = int(np.clip(y_norm, 0.0, 1.0) * h + 0.5)
    cv2.circle(frame, (cx, cy), radius, color, -1)


def compute_metrics(preds, gts, times, latencies):
    diffs = np.linalg.norm(preds - gts, axis=1)
    mean_L2 = float(np.mean(diffs))
    mean_L2_squared = float(np.mean(diffs ** 2))
    median_L2 = float(np.median(diffs))
    p90_L2 = float(np.percentile(diffs, 90))
    p95_L2 = float(np.percentile(diffs, 95))
    max_L2 = float(np.max(diffs))

    # hit@r
    def hit(r): return float(np.mean(diffs <= r))
    hit_02 = hit(0.02)
    hit_05 = hit(0.05)
    hit_10 = hit(0.1)
    hit_20 = hit(0.2)

    # hit_auc（0.0〜0.2間のAUC）
    xs = np.linspace(0.0, 0.2, 100)
    ys = [np.mean(diffs <= x) for x in xs]
    hit_auc = float(np.trapz(ys, xs) / 0.2)

    # 推論のジッタ（隣接フレーム間の距離）
    if len(preds) > 1:
        pj = np.linalg.norm(np.diff(preds, axis=0), axis=1)
        pred_jitter_mean = float(np.mean(pj))
        pred_jitter_p90 = float(np.percentile(pj, 90))
    else:
        pred_jitter_mean = pred_jitter_p90 = 0.0

    latency_ms_mean = float(np.mean(latencies))
    latency_ms_p50 = float(np.percentile(latencies, 50))
    latency_ms_p95 = float(np.percentile(latencies, 95))

    return {
        "mean_L2": mean_L2,
        "mean_L2_squared": mean_L2_squared,
        "median_L2": median_L2,
        "p90_L2": p90_L2,
        "p95_L2": p95_L2,
        "max_L2": max_L2,
        "hit@0.02": hit_02,
        "hit@0.05": hit_05,
        "hit@0.1": hit_10,
        "hit@0.2": hit_20,
        "hit_auc": hit_auc,
        "pred_jitter_mean": pred_jitter_mean,
        "pred_jitter_p90": pred_jitter_p90,
        "latency_ms_mean": latency_ms_mean,
        "latency_ms_p50": latency_ms_p50,
        "latency_ms_p95": latency_ms_p95,
    }


def main():
    args = parse_args()
    video_path = Path(args.video)
    labels_path = Path(args.labels)
    flow_dir = Path(args.flow_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    vid_id = args.video_id or video_path.stem

    # ---- load memmap ----
    flow_uv = np.lib.format.open_memmap(flow_dir / f"{vid_id}.flow_uv.npy", mode="r")
    frame_ts = np.load(flow_dir / f"{vid_id}.frame_ts.npy")
    flow_ts = np.load(flow_dir / f"{vid_id}.flow_ts.npy")
    T, C, H, W = flow_uv.shape
    assert C == 2

    # ---- model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlowGRURegressor(emb_dim=128, hidden=256, num_layers=1, dropout=0.1).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
    else:
        model.load_state_dict(ckpt, strict=False)
    model.eval()

    # ---- labels ----
    label_ts, label_xy, label_conf = load_labels(labels_path)

    # ---- video ----
    cap = cv2.VideoCapture(str(video_path))
    orig_w, orig_h = int(cap.get(3)), int(cap.get(4))
    disp_w = args.display_scale if args.display_scale > 0 else orig_w
    disp_h = int(round(orig_h * disp_w / orig_w)) if disp_w != orig_w else orig_h

    # ---- writer ----
    out_path = Path(args.write_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (disp_w, disp_h))

    # ---- run ----
    preds, gts, latencies = [], [], []
    K, d = args.K, args.dilation
    start_t = K - 1
    max_steps = args.max_steps or (T - start_t)

    for step, t in enumerate(range(start_t, T)):
        if step >= max_steps:
            break
        s = t - (K - 1) * d
        idxs = [min(T - 1, s + i * d) for i in range(K)]
        seq = np.asarray(flow_uv[idxs], dtype=np.float32)
        x = torch.as_tensor(seq[None, ...], device=device)

        t0 = time.time()
        with torch.no_grad():
            pred = model(x).detach().cpu().numpy()[0]
        latency_ms = (time.time() - t0) * 1000
        latencies.append(latency_ms)

        li = nearest_label(float(flow_ts[t]), label_ts, args.tol)
        if li >= 0:
            gx, gy = label_xy[li]
            preds.append(pred)
            gts.append([gx, gy])

        cap.set(cv2.CAP_PROP_POS_MSEC, float(frame_ts[t] * 1000.0))
        ok, frame = cap.read()
        if not ok:
            continue
        if (frame.shape[1], frame.shape[0]) != (disp_w, disp_h):
            frame = cv2.resize(frame, (disp_w, disp_h))
        draw_dot(frame, pred[0], pred[1], (0, 255, 0))
        if li >= 0:
            draw_dot(frame, gx, gy, (0, 0, 255))
        cv2.putText(frame, f"t={t} ({latency_ms:.1f}ms)", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Gaze Demo (green=pred, red=gt)", frame)
        writer.write(frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # ---- 評価 ----
    preds, gts = np.array(preds), np.array(gts)
    metrics = compute_metrics(preds, gts, flow_ts[start_t:start_t + len(preds)], latencies)

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n==== Evaluation Results ====")
    for k, v in metrics.items():
        print(f"{k:20s}: {v:.6f}")
    print(f"\nSaved overlay video to: {out_path}")
    print(f"Saved metrics to: {outdir / 'metrics.json'}")


if __name__ == "__main__":
    main()
