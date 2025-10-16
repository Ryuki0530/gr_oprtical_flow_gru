#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
30fpsへ正規化しつつ、隣接フレーム間の光フロー(u,v)をメモリ節約で前計算してNPZ保存。
- 低メモリ: ストリーミング処理 + np.memmap に逐次書き込み（RAM爆発回避）
- 進捗表示: tqdm（無ければ簡易print）

3パス:
 A) 採択フレーム数の算出 + p95推定用サンプル収集
 B) p95クリップ後の u/v mean/std 集計
 C) 標準化済み(u,v)を memmap に逐次書き込み → NPZ保存

出力:
  {outdir}/{video_id}.npz           # flow_uv (T,2,H,W), frame_ts (N,), flow_ts (T,)
  {outdir}/{video_id}.stats.json
  {outdir}/{video_id}.meta.json

実行例：
python scripts/precompute_flow_npz.py --outdir data/precomputed/flow --method tvl1  --target-fps 30 --size 112 112 --clip-percentile 95 --video data/raw/videos/7d8b9b9f-7781-4357-a695-c88f7c7f7591.mp4 
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2

# 進捗バー（tqdm が無ければダミー）
try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def parse_args():
    p = argparse.ArgumentParser(description="Precompute optical flow (u,v) to NPZ (low-memory).")
    p.add_argument("--video", type=str, required=True, help="入力動画 (mp4/avi)")
    p.add_argument("--outdir", type=str, required=True, help="出力ディレクトリ")
    p.add_argument("--video-id", type=str, default=None, help="出力名に使うID（省略時はstem）")
    p.add_argument("--method", type=str, default="tvl1", choices=["tvl1", "farneback"],
                   help="tvl1(推奨; opencv-contrib) / farneback(フォールバック)")
    p.add_argument("--target-fps", type=float, default=30.0, help="正規化FPS")
    p.add_argument("--size", type=int, nargs=2, default=[112, 112], metavar=("H", "W"), help="出力解像度")
    p.add_argument("--clip-percentile", type=float, default=95.0, help="ロバストクリップ百分位(p95)")
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"], help="保存dtype")
    p.add_argument("--sample-frame-step", type=int, default=3, help="p95推定のフローフレーム間引き")
    p.add_argument("--sample-pixel-step", type=int, default=4, help="p95推定の画素間引き")
    p.add_argument("--resize-interp", type=str, default="area", choices=["area", "linear"], help="縮小補間")
    p.add_argument("--verbose", action="store_true", help="詳細ログ")
    return p.parse_args()


def open_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-3:
        fps = 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, float(fps), int(count)


def make_estimator(method: str):
    if method == "tvl1" and hasattr(cv2, "optflow") and hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        return "tvl1", cv2.optflow.DualTVL1OpticalFlow_create()
    return "farneback", None


def to_gray_resized(bgr, H, W, interp):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA if interp == "area" else cv2.INTER_LINEAR)
    return gray


def compute_flow(prev_gray, gray, method_used, tvl1_obj):
    if method_used == "tvl1" and tvl1_obj is not None:
        return cv2.optflow.DualTVL1OpticalFlow.calc(tvl1_obj, prev_gray, gray, None)
    return cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def robust_percentile(arr, p):
    p = float(np.clip(p, 50.0, 100.0))
    return float(np.percentile(arr, p)) if arr.size else 0.0


def target_timeline(orig_fps, frame_count, target_fps):
    duration = frame_count / orig_fps if frame_count > 0 else 0.0
    k_max = int(math.floor(duration * target_fps + 1e-6))
    tgt_ts = np.arange(k_max, dtype=np.float64) / target_fps
    return tgt_ts  # 長さN(採択フレーム数の目安)


def stream_pass(video_path: Path, H, W, interp, target_fps, orig_fps, frame_count,
                callback_per_pair, desc="pass", verbose=False):
    """
    30fps相当の等間隔時刻に最も近いフレームを、1回のストリーミング走査で逐次選択。
    選ばれた連続フレームペアごとに callback_per_pair(prev_gray, gray, end_ts, idx_pair) を呼ぶ。
    返り値: kept_frame_ts(np.ndarray), kept_count(int)
    """
    tgt_ts = target_timeline(orig_fps, frame_count, target_fps)
    kept_N = len(tgt_ts)
    if kept_N == 0:
        raise RuntimeError("Too short video for target FPS.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video: {video_path}")

    # ストリーミングで近傍選択：orig_ts を増やしつつ各 tgt_ts を最近傍で拾う
    kept_frames_gray = []  # 直近2枚だけ保持
    kept_ts = []
    t_ptr = 0  # 次に欲しい target のインデックス
    i = 0

    total_steps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    prog = tqdm(total=total_steps, desc=desc) if tqdm else None

    prev_frame_bgr = None
    prev_ts = None
    picked_prev = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur_ts = i / orig_fps
        i += 1
        if prog: prog.update(1)

        # target時刻に到達するまで進める→最近傍を確定
        while t_ptr < kept_N and (cur_ts >= tgt_ts[t_ptr]):
            # 直前のフレーム(prev)と現在(cur)のどちらが tgt に近いか
            if prev_frame_bgr is None:
                pick_bgr = frame
                pick_ts = cur_ts
            else:
                if abs(prev_ts - tgt_ts[t_ptr]) <= abs(cur_ts - tgt_ts[t_ptr]):
                    pick_bgr = prev_frame_bgr
                    pick_ts = prev_ts
                else:
                    pick_bgr = frame
                    pick_ts = cur_ts

            gray = to_gray_resized(pick_bgr, H, W, interp)
            kept_frames_gray.append(gray)
            kept_ts.append(pick_ts)
            t_ptr += 1

            # 2枚溜まったらフロー計算コールバックを呼ぶ
            if len(kept_frames_gray) >= 2:
                prev_gray = kept_frames_gray[-2]
                gray_now = kept_frames_gray[-1]
                end_ts = kept_ts[-1]
                callback_per_pair(prev_gray, gray_now, end_ts, len(kept_ts)-1)

        prev_frame_bgr = frame
        prev_ts = cur_ts

    if prog: prog.close()
    cap.release()
    return np.asarray(kept_ts, dtype=np.float64), len(kept_ts)


def main():
    args = parse_args()
    video_path = Path(args.video)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    video_id = args.video_id if args.video_id else video_path.stem

    # open once (for meta)
    cap0, orig_fps, frame_count = open_video(video_path)
    cap0.release()

    H, W = int(args.size[0]), int(args.size[1])
    method_used, tvl1 = make_estimator(args.method)

    # ---------- Pass A: 採択フレーム数 + p95サンプル ----------
    mag_samples = []

    def cb_passA(prev_gray, gray, end_ts, idx_pair):
        # フロー計算（float32）
        flow = compute_flow(prev_gray, gray, method_used, tvl1)
        # サンプル間引き
        if (idx_pair % max(1, args.sample_frame_step)) == 0:
            fx = flow[::args.sample_pixel_step, ::args.sample_pixel_step, 0]
            fy = flow[::args.sample_pixel_step, ::args.sample_pixel_step, 1]
            mag = np.sqrt(fx*fx + fy*fy).ravel()
            mag_samples.append(mag)

    kept_ts_A, keptN = stream_pass(
        video_path, H, W, args.resize_interp, args.target_fps, orig_fps, frame_count,
        cb_passA, desc="Pass A (count+p95)", verbose=args.verbose
    )
    T = keptN - 1  # フローフレーム数
    if T <= 0:
        raise RuntimeError("Not enough frames after normalization (need >=2).")

    mag_samples = np.concatenate(mag_samples) if len(mag_samples) else np.array([0.0], np.float32)
    mag_p95 = robust_percentile(mag_samples, args.clip_percentile)

    # ---------- Pass B: p95クリップ後の u/v mean/std 集計 ----------
    u_vals, v_vals = [], []

    def cb_passB(prev_gray, gray, end_ts, idx_pair):
        flow = compute_flow(prev_gray, gray, method_used, tvl1)  # (H,W,2)
        u = flow[..., 0]; v = flow[..., 1]
        mag = np.sqrt(u*u + v*v)
        scale = np.ones_like(mag, np.float32)
        mask = mag > mag_p95
        scale[mask] = mag_p95 / (mag[mask] + 1e-6)
        u_c = u * scale; v_c = v * scale
        # サンプル間引きで集計
        u_vals.append(u_c[::args.sample_pixel_step, ::args.sample_pixel_step].ravel())
        v_vals.append(v_c[::args.sample_pixel_step, ::args.sample_pixel_step].ravel())

    _kept_ts_B, _ = stream_pass(
        video_path, H, W, args.resize_interp, args.target_fps, orig_fps, frame_count,
        cb_passB, desc="Pass B (mean/std)", verbose=args.verbose
    )

    u_vals = np.concatenate(u_vals).astype(np.float32)
    v_vals = np.concatenate(v_vals).astype(np.float32)
    u_mean, u_std = float(np.mean(u_vals)), float(np.std(u_vals) + 1e-6)
    v_mean, v_std = float(np.mean(v_vals)), float(np.std(v_vals) + 1e-6)

    # ---------- Pass C: 標準化 → memmap に逐次書き込み ----------
    storage_dtype = np.float16 if args.dtype == "float16" else np.float32
    # memmapファイル（一時）：フロー (T,2,H,W)
    tmp_dir = outdir / "_tmp_memmap"; tmp_dir.mkdir(parents=True, exist_ok=True)
    mmap_path = tmp_dir / f"{video_id}__flow_uv.mmap"
    flow_uv_mm = np.memmap(mmap_path, dtype=np.float32, mode="w+", shape=(T, 2, H, W))
    flow_ts = np.zeros((T,), dtype=np.float64)

    idx_write = {"t": 0}

    def cb_passC(prev_gray, gray, end_ts, idx_pair):
        flow = compute_flow(prev_gray, gray, method_used, tvl1)
        u = flow[..., 0]; v = flow[..., 1]
        mag = np.sqrt(u*u + v*v)
        scale = np.ones_like(mag, np.float32)
        mask = mag > mag_p95
        scale[mask] = mag_p95 / (mag[mask] + 1e-6)
        u = (u * scale - u_mean) / u_std
        v = (v * scale - v_mean) / v_std
        t = idx_write["t"]
        if t < T:
            flow_uv_mm[t, 0] = u
            flow_uv_mm[t, 1] = v
            flow_ts[t] = float(end_ts)
            idx_write["t"] += 1

    kept_ts_C, _ = stream_pass(
        video_path, H, W, args.resize_interp, args.target_fps, orig_fps, frame_count,
        cb_passC, desc="Pass C (write memmap)", verbose=args.verbose
    )
    frame_ts = kept_ts_C  # 採択フレームの時刻（長さ N = T+1）

    # memmap → ndarray（ビューなのでRAMコピーは最小限）
    flow_uv = np.asarray(flow_uv_mm, dtype=np.float32)
    # 保存dtypeに変換
    flow_uv_out = flow_uv.astype(storage_dtype, copy=False)

    # ---------- 保存 ----------
    npz_path = outdir / f"{video_id}.npz"
    np.savez_compressed(npz_path, flow_uv=flow_uv_out, frame_ts=frame_ts, flow_ts=flow_ts)

    stats = {
        "clip_percentile": float(args.clip_percentile),
        "mag_p95": float(mag_p95),
        "u_mean": u_mean, "u_std": u_std,
        "v_mean": v_mean, "v_std": v_std,
        "H": int(H), "W": int(W),
        "storage_dtype": "float16" if storage_dtype == np.float16 else "float32",
        "sample_frame_step": int(args.sample_frame_step),
        "sample_pixel_step": int(args.sample_pixel_step),
    }
    meta = {
        "video_id": video_id,
        "video_path": str(video_path),
        "orig_fps": float(orig_fps),
        "target_fps": float(args.target_fps),
        "frame_count_src": int(frame_count),
        "frame_count_kept": int(len(frame_ts)),
        "flow_count": int(len(flow_ts)),
        "method_requested": args.method,
        "method_used": method_used,
        "resize_interp": args.resize_interp,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "library_versions": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "tqdm": (getattr(tqdm, '__version__', None) if tqdm else None),
        },
    }

    (outdir / f"{video_id}.stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / f"{video_id}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 後始末：memmap一時ファイルは消してOK（NPZに固めたため）
    try:
        del flow_uv_mm
        os.remove(mmap_path)
    except Exception:
        pass

    print(f"[OK] Saved NPZ: {npz_path}")
    print(f"[OK] Stats/Meta: {video_id}.stats.json / {video_id}.meta.json")
    print(f"[INFO] method_used={meta['method_used']}, kept_frames={len(frame_ts)}, flows={len(flow_ts)}, "
          f"p95={stats['mag_p95']:.4f}, u_std={stats['u_std']:.4f}, v_std={stats['v_std']:.4f}")


if __name__ == "__main__":
    main()
