#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元動画 + 光フロー(NPZ) の同期可視化ツール
- NPZ: flow_uv (T,2,H,W), frame_ts (N,), flow_ts (T,)
- stats.json: u_mean, u_std, v_mean, v_std, mag_p95 など

操作:
  ← / →        : 1フレーム移動
  , / .        : 5フレーム移動
  [ / ]        : 20フレーム移動
  p            : 再生/一時停止
  s            : 現在の4面パネルPNG保存
  a / z        : 矢印スケールを増減
  1 / 2        : 矢印間引きステップを減/増
  h            : ヘルプ表示切替
  q / ESC      : 終了
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Visualize optical flow NPZ with the source video.")
    p.add_argument("--video", type=str, required=True, help="Path to source video (mp4/avi)")
    p.add_argument("--npz", type=str, required=True, help="Path to NPZ (flow_uv, frame_ts, flow_ts)")
    p.add_argument("--stats", type=str, required=True, help="Path to stats.json (for de-standardizing u,v)")
    p.add_argument("--window", type=str, default="FlowViz", help="OpenCV window name")
    p.add_argument("--fps", type=float, default=30.0, help="Playback FPS for autoplay")
    p.add_argument("--play", action="store_true", help="Start in autoplay mode")
    p.add_argument("--arrow-step", type=int, default=8, help="Arrow sampling step (pixels)")
    p.add_argument("--arrow-scale", type=float, default=1.0, help="Arrow length scale factor")
    p.add_argument("--show-help", action="store_true", help="Show help overlay initially")
    return p.parse_args()


def load_npz(npz_path: Path):
    z = np.load(npz_path)
    flow_uv = z["flow_uv"]      # (T,2,H,W), float16/32
    frame_ts = z["frame_ts"]    # (N,)
    flow_ts  = z["flow_ts"]     # (T,)
    # cast to float32/64 for math
    return flow_uv.astype(np.float32), frame_ts.astype(np.float64), flow_ts.astype(np.float64)


def load_stats(stats_path: Path):
    d = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    return {
        "u_mean": float(d.get("u_mean", 0.0)),
        "u_std":  float(d.get("u_std", 1.0)),
        "v_mean": float(d.get("v_mean", 0.0)),
        "v_std":  float(d.get("v_std", 1.0)),
        "mag_p95": float(d.get("mag_p95", 1.0)),
    }


def decode_video_all(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, ts = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        ts.append(i / fps)
        i += 1
    cap.release()
    return frames, np.asarray(ts, dtype=np.float64), float(fps)


def nearest_indices(orig_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(orig_ts, target_ts, side="left")
    idx = np.clip(idx, 0, len(orig_ts) - 1)
    left = np.clip(idx - 1, 0, len(orig_ts) - 1)
    choose_left = np.abs(orig_ts[left] - target_ts) <= np.abs(orig_ts[idx] - target_ts)
    return np.where(choose_left, left, idx)


def destandardize_flow(flow_uv_std: np.ndarray, stats: dict) -> np.ndarray:
    # (T,2,H,W) -> (T,2,H,W) in original scale (after p95 clipping at preprocessing)
    u = flow_uv_std[:, 0] * stats["u_std"] + stats["u_mean"]
    v = flow_uv_std[:, 1] * stats["v_std"] + stats["v_mean"]
    return np.stack([u, v], axis=1)


def flow_to_hsv_bgr(u: np.ndarray, v: np.ndarray, clip_mag: float) -> np.ndarray:
    mag = np.sqrt(u*u + v*v)
    ang = np.arctan2(v, u)  # [-pi, pi]
    hue = ((ang + np.pi) / (2*np.pi) * 180.0).astype(np.uint8)  # OpenCV HSV hue: 0..180
    val = np.clip(mag / max(1e-6, clip_mag), 0.0, 1.0)
    hsv = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = 255
    hsv[..., 2] = (val * 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr


def draw_quiver_bgr(base_bgr: np.ndarray, u: np.ndarray, v: np.ndarray,
                    step: int = 8, scale: float = 1.0, color=(0,255,0)) -> np.ndarray:
    H, W = u.shape
    out = base_bgr.copy()
    step = max(1, int(step))
    for y in range(0, H, step):
        for x in range(0, W, step):
            dx = float(u[y, x] * scale)
            dy = float(v[y, x] * scale)
            x2 = int(round(x + dx))
            y2 = int(round(y + dy))
            cv2.arrowedLine(out, (x, y), (x2, y2), color, 1, tipLength=0.35)
    return out


def mag_heatmap(u: np.ndarray, v: np.ndarray, clip_mag: float) -> np.ndarray:
    mag = np.sqrt(u*u + v*v)
    norm = np.clip(mag / max(1e-6, clip_mag), 0.0, 1.0)
    hm = (norm * 255.0).astype(np.uint8)
    return cv2.applyColorMap(hm, cv2.COLORMAP_JET)


def tile_2x2(a, b, c, d):
    top = np.hstack([a, b])
    bot = np.hstack([c, d])
    return np.vstack([top, bot])


def put_text_multi(img, lines, org=(8, 18), color=(255,255,255), scale=0.5, thick=1, line_h=16):
    x, y = org
    for s in lines:
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y += line_h
    return img


def main():
    args = parse_args()

    flow_uv_std, frame_ts, flow_ts = load_npz(Path(args.npz))
    stats = load_stats(Path(args.stats))
    flows = destandardize_flow(flow_uv_std, stats)  # (T,2,H,W)

    # 動画を読んで、flow_ts に最も近いフレームを使う（同期）
    frames, vid_ts, vid_fps = decode_video_all(Path(args.video))
    T, _, H, W = flows.shape
    pick = nearest_indices(vid_ts, flow_ts)  # 長さT
    # 可視化はフロー解像度に合わせる
    resized = [cv2.resize(frames[i], (W, H), interpolation=cv2.INTER_AREA) for i in pick]

    cv2.namedWindow(args.window, cv2.WINDOW_NORMAL)
    playing = args.play
    delay_ms = max(1, int(1000.0 / args.fps))
    i = 0
    arrow_step = max(1, int(args.arrow_step))
    arrow_scale = float(args.arrow_scale)
    show_help = bool(args.show_help)

    while True:
        i = max(0, min(T-1, i))
        base = resized[i]
        u = flows[i, 0]
        v = flows[i, 1]

        hsv_bgr = flow_to_hsv_bgr(u, v, stats["mag_p95"])
        overlay = draw_quiver_bgr(base, u, v, step=arrow_step, scale=arrow_scale, color=(0,255,0))
        heat = mag_heatmap(u, v, stats["mag_p95"])

        panel = tile_2x2(base, hsv_bgr, overlay, heat)

        if show_help:
            lines = [
                f"t={i+1}/{T}  ts={flow_ts[i]:.3f}s  (video fps≈{vid_fps:.1f})",
                "Keys: Left/Right=±1,  ','/'.'=±5,  '['/']'=±20,  p=play/pause",
                "      s=save PNG,  a/z=arrow scale ±,  1/2=arrow step ∓,  h=toggle help,  q=quit",
                f"Arrow step={arrow_step}  scale={arrow_scale:.2f}  clip(p95)={stats['mag_p95']:.4f}",
            ]
            put_text_multi(panel, lines, org=(10, 22), scale=0.55)

        cv2.imshow(args.window, panel)
        key = cv2.waitKey(1 if playing else 0) & 0xFFFF

        if playing:
            time.sleep(delay_ms / 1000.0)
            i += 1
            if i >= T:
                i = T-1
                playing = False
            continue

        if key in (ord('q'), 27):
            break
        elif key == ord('p'):
            playing = not playing
        elif key == ord('s'):
            out_png = Path(args.npz).with_suffix("").as_posix() + f"_vis_{i:06d}.png"
            cv2.imwrite(out_png, panel)
            print(f"[Saved] {out_png}")
        elif key in (81, ord('h')):  # Left or 'h' keycode on some platforms
            i -= 1
        elif key in (83, ord('l')):  # Right or 'l'
            i += 1
        elif key == ord(','):
            i -= 5
        elif key == ord('.'):
            i += 5
        elif key == ord('['):
            i -= 20
        elif key == ord(']'):
            i += 20
        elif key == ord('h'):
            show_help = not show_help
        elif key == ord('a'):
            arrow_scale *= 1.2
        elif key == ord('z'):
            arrow_scale /= 1.2
        elif key == ord('1'):
            arrow_step = max(1, arrow_step - 1)
        elif key == ord('2'):
            arrow_step += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
