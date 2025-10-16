#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build training/validation indices by matching flow windows to Ego4D gaze labels.

Enhancements:
- NEW: --split-config YAML で train/val/test を明示指定（最優先）。
- 既存: splitファイル(train_videos.txt/val_videos.txt) も引き続きサポート（フォールバック）。
- 既存: --only-ids / --only-list で個別指定（YAMLよりさらに優先）。
- 既存: 欠損NPZ/CSVはスキップし、ログに記録（missing_flow.txt / missing_labels.txt / errors.log）。

Outputs:
  - {index_out}/train_index.csv
  - {index_out}/val_index.csv
  - {index_out}/index_stats.json
  - Logs under {index_out}/:
      build_index.log, missing_flow.txt, missing_labels.txt, errors.log
      _per_video_{split}/*.csv (when --save-debug)
"""

import argparse
from pathlib import Path
import json
import traceback
import numpy as np
import pandas as pd
from datetime import datetime

# Optional progress bar
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# Optional YAML
try:
    import yaml
except Exception:
    yaml = None


def parse_args():
    ap = argparse.ArgumentParser(description="Build train/val indices by matching flow windows to Ego4D gaze labels.")
    ap.add_argument("--flow-dir", type=str, required=True, help="Directory with {video_id}.npz")
    ap.add_argument("--labels-dir", type=str, required=True, help="Directory with {video_id}.csv")
    ap.add_argument("--splits-dir", type=str, default=None, help="Dir with train_videos.txt / val_videos.txt (fallback)")
    ap.add_argument("--split-config", type=str, default=None, help="YAML with explicit train/val IDs")
    ap.add_argument("--index-out", type=str, required=True, help="Output directory for index CSVs and logs")
    ap.add_argument("--window", type=int, default=10, help="Window length K")
    ap.add_argument("--step", type=int, default=1, help="Stride between windows (in flow frames)")
    ap.add_argument("--label-tol-s", type=float, default=0.033, help="Max time gap between flow_ts and label ts")
    ap.add_argument("--min-confidence", type=float, default=0.0, help="Minimum label confidence")
    ap.add_argument("--ts-column", type=str, default="canonical_timestamp_s",
                    choices=["canonical_timestamp_s", "component_timestamp_s"])
    ap.add_argument("--save-debug", action="store_true", help="Also save per-video index CSVs")
    # Target filtering (highest priority)
    ap.add_argument("--only-ids", type=str, default=None, help="Comma-separated video_id stems to process")
    ap.add_argument("--only-list", type=str, default=None, help="Text file listing video_id stems to process")
    return ap.parse_args()


# ---------- Utilities ----------

def log_append(path: Path, msg: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(msg.rstrip() + "\n")


def normalize_id_token(s: str) -> str:
    # 1トークン目、カンマ前、#前、拡張子除去
    s = s.split("#", 1)[0].strip()
    s = s.split(",", 1)[0].strip()
    s = s.split()[0].strip()
    return Path(s).stem


def read_id_list_file(path: Path) -> list[str]:
    if not path or not path.exists():
        return []
    items = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        items.append(normalize_id_token(line))
    return items


def read_split_list(path: Path) -> list[str]:
    if not path or not path.exists():
        return []
    vids = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        vids.append(normalize_id_token(line))
    return vids


def read_split_yaml(path: Path) -> tuple[list[str], list[str], list[str]]:
    if not path or not path.exists():
        return [], [], []
    if yaml is None:
        raise RuntimeError("YAML config is specified but PyYAML is not installed. `pip install pyyaml`")

    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    # direct lists
    train = [normalize_id_token(x) for x in (cfg.get("train") or [])]
    val   = [normalize_id_token(x) for x in (cfg.get("val") or [])]
    test  = [normalize_id_token(x) for x in (cfg.get("test") or [])]

    # external list files
    if cfg.get("train_list_file"):
        train = read_id_list_file(Path(cfg["train_list_file"]))
    if cfg.get("val_list_file"):
        val = read_id_list_file(Path(cfg["val_list_file"]))
    if cfg.get("test_list_file"):
        test = read_id_list_file(Path(cfg["test_list_file"]))

    # optional exclude
    exclude = set(normalize_id_token(x) for x in (cfg.get("exclude") or []))
    train = [x for x in train if x not in exclude]
    val   = [x for x in val if x not in exclude]
    test  = [x for x in test if x not in exclude]

    # remove duplicates across splits (train wins > val > test)
    seen = set()
    t2 = []
    for x in train:
        if x not in seen:
            t2.append(x); seen.add(x)
    v2 = []
    for x in val:
        if x not in seen:
            v2.append(x); seen.add(x)
    s2 = []
    for x in test:
        if x not in seen:
            s2.append(x); seen.add(x)

    return t2, v2, s2


# ---------- Data loading ----------

def load_flow_npz(npz_path: Path):
    z = np.load(npz_path, mmap_mode="r")
    flow_ts = z["flow_ts"].astype(np.float64)
    flow_uv = z["flow_uv"]  # (T,2,H,W) standardized; lazy via mmap
    return flow_ts, flow_uv


def load_labels_csv(csv_path: Path, ts_col_prefer: str):
    if not csv_path.exists():
        raise FileNotFoundError(f"Label CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)

    ts_col = ts_col_prefer if ts_col_prefer in df.columns else (
        "component_timestamp_s" if "component_timestamp_s" in df.columns else None
    )
    if ts_col is None:
        raise ValueError(f"No timestamp column in {csv_path}")

    for c in ["norm_pos_x", "norm_pos_y"]:
        if c not in df.columns:
            raise ValueError(f"Label CSV missing column '{c}': {csv_path}")

    if "confidence" not in df.columns:
        df["confidence"] = 1.0

    df = df[[ts_col, "norm_pos_x", "norm_pos_y", "confidence"]].dropna()
    df = df[(df["norm_pos_x"] >= 0.0) & (df["norm_pos_x"] <= 1.0) &
            (df["norm_pos_y"] >= 0.0) & (df["norm_pos_y"] <= 1.0)]
    df = df.sort_values(ts_col).reset_index(drop=True)

    ts = df[ts_col].astype(np.float64).to_numpy()
    xy = df[["norm_pos_x", "norm_pos_y"]].to_numpy(dtype=np.float32)
    conf = df["confidence"].to_numpy(dtype=np.float32)
    return ts, xy, conf, ts_col


def nearest_label(flow_time: float, label_ts: np.ndarray, tol_s: float):
    import bisect
    pos = bisect.bisect_left(label_ts, flow_time)
    cand = []
    if pos < len(label_ts):
        cand.append(pos)
    if pos > 0:
        cand.append(pos - 1)
    if not cand:
        return -1, float("inf")
    dists = [abs(label_ts[i] - flow_time) for i in cand]
    j = int(np.argmin(dists))
    idx = cand[j]
    dist = dists[j]
    if dist <= tol_s:
        return idx, dist
    return -1, float("inf")


def build_index_for_video(video_id: str, flow_dir: Path, labels_dir: Path,
                          K: int, step: int, tol_s: float, min_conf: float,
                          ts_col_pref: str, save_debug: bool, outdir_debug: Path):
    npz_path = flow_dir / f"{video_id}.npz"
    csv_path = labels_dir / f"{video_id}.csv"

    flow_ts, flow_uv = load_flow_npz(npz_path)
    label_ts, label_xy, label_conf, ts_col_used = load_labels_csv(csv_path, ts_col_pref)

    T = len(flow_ts)
    rows = []
    H = int(flow_uv.shape[2]); W = int(flow_uv.shape[3])

    rng = range(K - 1, T, step)
    it = tqdm(rng, desc=f"Index {video_id}") if tqdm else rng

    for t in it:
        start = t - (K - 1)
        end = t

        li, dist = nearest_label(float(flow_ts[t]), label_ts, tol_s)
        if li < 0:
            rows.append((video_id, start, end, float(flow_ts[t]),
                         np.nan, np.nan, np.nan, 0.0, True))
            continue

        x, y = float(label_xy[li, 0]), float(label_xy[li, 1])
        conf = float(label_conf[li])
        drop = conf < min_conf

        # mean |flow| over window (standardized units)
        uv = flow_uv[start:end+1]  # (K,2,H,W)
        u = np.asarray(uv[:, 0], dtype=np.float32)
        v = np.asarray(uv[:, 1], dtype=np.float32)
        mag = np.sqrt(u * u + v * v)
        mean_mag = float(mag.mean())

        rows.append((video_id, start, end, float(flow_ts[t]),
                     x, y, mean_mag, conf, drop))

    df = pd.DataFrame(rows, columns=[
        "video_id", "start_idx", "end_idx", "label_ts",
        "target_x", "target_y", "mean_flow_mag", "conf", "drop_flag"
    ])

    if save_debug:
        outdir_debug.mkdir(parents=True, exist_ok=True)
        df.to_csv(outdir_debug / f"{video_id}_index.csv", index=False, encoding="utf-8")

    valid_ratio = float((~df["drop_flag"]).mean()) if len(df) else 0.0
    summary = {
        "video_id": video_id,
        "T_flows": int(T),
        "K": int(K),
        "step": int(step),
        "ts_col_used": ts_col_used,
        "tol_s": float(tol_s),
        "min_conf": float(min_conf),
        "valid_ratio": valid_ratio,
        "H": int(H), "W": int(W),
    }
    return df, summary


def main():
    args = parse_args()
    flow_dir = Path(args.flow_dir)
    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.index_out); out_dir.mkdir(parents=True, exist_ok=True)

    # Logs
    log_main = out_dir / "build_index.log"
    log_missing_flow = out_dir / "missing_flow.txt"
    log_missing_labels = out_dir / "missing_labels.txt"
    log_errors = out_dir / "errors.log"
    for p in [log_main, log_missing_flow, log_missing_labels, log_errors]:
        if p.exists():
            p.unlink()

    log_append(log_main, f"[START] {datetime.utcnow().isoformat()}Z")
    log_append(log_main, f"flow_dir={flow_dir}")
    log_append(log_main, f"labels_dir={labels_dir}")
    log_append(log_main, f"split_config={args.split_config}")
    log_append(log_main, f"splits_dir={args.splits_dir}")
    log_append(log_main, f"index_out={out_dir}")

    # --- Resolve target IDs (priority: only-* > split-config > splits_dir > auto 80/20) ---
    only_ids = []
    if args.only_ids:
        only_ids = [normalize_id_token(tok) for tok in args.only_ids.split(",") if tok.strip()]
    if args.only_list:
        only_ids = read_id_list_file(Path(args.only_list))
    if only_ids:
        train_list = only_ids
        val_list = []
        log_append(log_main, f"[INFO] Using ONLY IDs (count={len(only_ids)}).")
    else:
        train_list, val_list = [], []
        if args.split_config:
            t, v, _ = read_split_yaml(Path(args.split_config))
            train_list, val_list = t, v
            log_append(log_main, f"[INFO] Loaded splits from YAML (train={len(t)}, val={len(v)}).")
        elif args.splits_dir:
            sd = Path(args.splits_dir)
            train_list = read_split_list(sd / "train_videos.txt")
            val_list   = read_split_list(sd / "val_videos.txt")
            log_append(log_main, f"[INFO] Loaded splits from text files (train={len(train_list)}, val={len(val_list)}).")

        if not train_list and not val_list:
            # Discover all npz and split 80/20
            all_ids = sorted([p.stem for p in flow_dir.glob("*.npz")])
            n = len(all_ids); n_train = max(1, int(n * 0.8))
            train_list, val_list = all_ids[:n_train], all_ids[n_train:]
            log_append(log_main, f"[WARN] No splits provided. Fallback 80/20 on {n} videos.")

    # --- Build each split ---
    summaries = []

    def build_split(video_ids: list[str], split_name: str):
        nonlocal summaries
        dfs = []
        dbg_dir = out_dir / f"_per_video_{split_name}"
        ids_iter = tqdm(video_ids, desc=f"Split {split_name}") if tqdm else video_ids
        for vid in ids_iter:
            npz_path = flow_dir / f"{vid}.npz"
            csv_path = labels_dir / f"{vid}.csv"

            if not npz_path.exists():
                log_append(log_missing_flow, vid)
                log_append(log_main, f"[WARN] skip {vid}: missing NPZ: {npz_path}")
                continue
            if not csv_path.exists():
                log_append(log_missing_labels, vid)
                log_append(log_main, f"[WARN] skip {vid}: missing CSV: {csv_path}")
                continue

            try:
                df_i, summ = build_index_for_video(
                    vid, flow_dir, labels_dir,
                    K=args.window, step=args.step, tol_s=args.label_tol_s,
                    min_conf=args.min_confidence, ts_col_pref=args.ts_column,
                    save_debug=args.save_debug, outdir_debug=dbg_dir
                )
                dfs.append(df_i)
                summaries.append(summ)
                log_append(log_main, f"[OK] {vid}: rows={len(df_i)}, valid_ratio={summ['valid_ratio']:.3f}")
            except Exception as e:
                msg = f"[ERR] {vid}: {e}"
                log_append(log_main, msg)
                tb = traceback.format_exc(limit=1).strip().replace("\n", " | ")
                log_append(log_errors, f"{vid} | {e} | {tb}")
                continue

        if dfs:
            df = pd.concat(dfs, ignore_index=True)
        else:
            df = pd.DataFrame(columns=[
                "video_id","start_idx","end_idx","label_ts",
                "target_x","target_y","mean_flow_mag","conf","drop_flag"
            ])
        out_csv = out_dir / f"{split_name}_index.csv"
        df.to_csv(out_csv, index=False, encoding="utf-8")
        log_append(log_main, f"[WRITE] {out_csv} rows={len(df)}")
        return df, out_csv

    df_train, out_train = build_split(train_list, "train")
    df_val, out_val = build_split(val_list, "val")

    stats = {
        "window": int(args.window),
        "step": int(args.step),
        "label_tolerance_s": float(args.label_tol_s),
        "min_confidence": float(args.min_confidence),
        "counts": {
            "train_rows": int(len(df_train)),
            "val_rows": int(len(df_val)),
            "train_valid_ratio": float((~df_train["drop_flag"]).mean()) if len(df_train) else 0.0,
            "val_valid_ratio": float((~df_val["drop_flag"]).mean()) if len(df_val) else 0.0,
        },
        "summaries": summaries,
        "logs": {
            "build_log": str((out_dir / 'build_index.log').as_posix()),
            "missing_flow": str((out_dir / 'missing_flow.txt').as_posix()),
            "missing_labels": str((out_dir / 'missing_labels.txt').as_posix()),
            "errors": str((out_dir / 'errors.log').as_posix()),
        }
    }
    (out_dir / "index_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    log_append(log_main, f"[DONE] {datetime.utcnow().isoformat()}Z")
    print(f"[OK] Wrote: {out_train}")
    print(f"[OK] Wrote: {out_val}")
    print(f"[OK] Stats: {out_dir/'index_stats.json'}")
    print(f"[LOG] See: {log_main}, {log_missing_flow.name}, {log_missing_labels.name}, {log_errors.name}")


if __name__ == "__main__":
    main()
