#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=str, required=True, help="raw videos dir")
    ap.add_argument("--out-dir",   type=str, required=True, help="output dir for *.rgb_end.npy / *.frame_ts.npy")
    ap.add_argument("--size",      type=int, nargs=2, default=[112,112], help="W H")
    ap.add_argument("--target-fps",type=float, default=30.0)
    ap.add_argument("--ids",       type=str, default=None, help="comma separated stems; default=all")
    return ap.parse_args()

def main():
    args = parse_args()
    vin = Path(args.video_dir)
    vout = Path(args.out_dir); vout.mkdir(parents=True, exist_ok=True)
    W, H = args.size

    ids = [p.stem for p in sorted(vin.glob("*.mp4"))] if not args.ids else [x.strip() for x in args.ids.split(",")]
    for vid in tqdm(ids, desc="rgb_precompute"):
        src = None
        for ext in (".mp4",".mkv",".avi",".mov"):
            p = (vin / f"{vid}{ext}")
            if p.exists(): src = p; break
        if src is None:
            print(f"[WARN] missing video: {vid}"); continue

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            print(f"[WARN] fail open: {src}"); continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        # サンプリング間隔（近傍フレームを選択）
        step = max(1, int(round(fps / args.target_fps)))
        frames_u8 = []
        ts = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            if idx % step == 0:
                # BGR->RGB, resize, (H,W,3) uint8
                fr = cv2.cvtColor(cv2.resize(frame, (W,H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                frames_u8.append(fr)
                # 秒単位timestamp（近似）
                t = idx / fps
                ts.append(t)
            idx += 1
        cap.release()
        if len(frames_u8)==0:
            print(f"[WARN] no frames after sampling: {vid}"); continue

        arr = np.stack(frames_u8, axis=0)   # (T, H, W, 3) uint8
        arr = np.transpose(arr, (0,3,1,2)) # (T, 3, H, W)
        np.save(vout / f"{vid}.rgb_end.npy", arr)          # memmap可能
        np.save(vout / f"{vid}.frame_ts.npy", np.asarray(ts, dtype=np.float64))

        meta = {"video_id": vid, "orig_fps": fps, "target_fps": args.target_fps, "T": int(arr.shape[0]), "size":[W,H]}
        (vout / f"{vid}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[OK] rgb precompute done.")

if __name__ == "__main__":
    main()
