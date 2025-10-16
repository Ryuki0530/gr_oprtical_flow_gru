#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir",  type=str, required=True, help="dir with {id}.npz")
    ap.add_argument("--out-dir", type=str, required=True, help="dir to write {id}.npy")
    ap.add_argument("--ids",     type=str, default=None, help="comma-separated ids (stems). If omitted, convert all npz in in-dir.")
    return ap.parse_args()

def main():
    args = parse_args()
    in_dir  = Path(args.in_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if args.ids:
        ids = [s.strip() for s in args.ids.split(",") if s.strip()]
    else:
        ids = [p.stem for p in sorted(in_dir.glob("*.npz"))]

    for vid in tqdm(ids, desc="convert"):
        npz_path = in_dir / f"{vid}.npz"
        if not npz_path.exists():
            print(f"[WARN] skip {vid}: missing {npz_path}")
            continue
        out_npy = out_dir / f"{vid}.flow_uv.npy"
        if out_npy.exists():
            # 既にあるならスキップ
            continue
        z = np.load(npz_path)  # ⚠ npzはメモリマップ不可 → 一括ロード
        flow = z["flow_uv"]    # (T,2,H,W) float16/32
        np.save(out_npy, flow) # .npyはmemmap可
        # ついでに時刻ファイルをコピー（軽量）
        for key in ["flow_ts", "frame_ts"]:
            if key in z.files:
                np.save(out_dir / f"{vid}.{key}.npy", z[key])
    print("[OK] done.")

if __name__ == "__main__":
    main()
