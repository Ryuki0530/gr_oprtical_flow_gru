# datasets/flow_gaze_dataset.py
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
import torch

class FlowGazeDataset(Dataset):
    def __init__(
        self,
        index_csv: str,
        flow_dir: str,
        K: int = 10,
        use_mmap: bool = True,
        drop_invalid: bool = True,
        dilation: int = 1,          # 1=間引きなし, 2なら end, end-2, end-4...
        weight_with_mag: bool = True,
        mag_clip: float = 3.0       # 重みの天井
    ):
        self.df = pd.read_csv(index_csv)
        if drop_invalid and "drop_flag" in self.df.columns:
            self.df = self.df[~self.df["drop_flag"].astype(bool)].reset_index(drop=True)
        self.flow_dir = Path(flow_dir)
        self.K = int(K)
        self.dilation = int(dilation)
        self.weight_with_mag = bool(weight_with_mag)
        self.mag_clip = float(mag_clip)

        # video_id -> lazy npz handle（mmapで低メモリ）
        self._handles = {}
        self._use_mmap = use_mmap

        # 型の安全策
        for col in ["start_idx", "end_idx"]:
            self.df[col] = self.df[col].astype(int)

    def __len__(self):
        return len(self.df)

    def _open_npz(self, video_id: str):
        # 優先: .npy (memmap)
        npy_dir = self.flow_dir
        npy_path = npy_dir / f"{video_id}.flow_uv.npy"
        if npy_path.exists():
            z = np.lib.format.open_memmap(npy_path, mode="r")  # (T,2,H,W), memmap
            class Handle: pass
            h = Handle()
            h.flow_uv = z
            return h

        # フォールバック: .npz（⚠ 全量ロード）
        npz_path = self.flow_dir / f"{video_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Flow file not found: {npy_path} or {npz_path}")
        z = np.load(npz_path)  # will keep in RAM
        class Handle: pass
        h = Handle()
        h.flow_uv = z["flow_uv"]
        return h


    def __getitem__(self, idx):
        """
        1サンプルを取り出す。
        - flow:  (K, 2, H, W)  float32   （標準化済みu,v）
        - target: (2,)         float32   （norm_pos_x, norm_pos_y）
        - weight: ()           float32   （動き重み）
        - video_id, end_idx: メタ情報
        dilation>1 の場合は end を可能な限り含みつつ、足りないときは先頭側を0まで切り詰める。
        """
        row = self.df.iloc[idx]
        vid   = row["video_id"]
        start = int(row["start_idx"])
        end   = int(row["end_idx"])
        x = float(row["target_x"])
        y = float(row["target_y"])
        mean_mag = float(row.get("mean_flow_mag", 1.0))

        # フロー配列ハンドル（.npy memmap 優先／フォールバックで .npz 全載せ）
        h = self._open_npz(vid)
        flow_uv = h.flow_uv  # shape: (T, 2, H, W)  memmap or ndarray
        T = flow_uv.shape[0]

        K = self.K
        d = self.dilation

        if d == 1:
            # 期待スライス
            s = start
            e = end + 1
            # 端で K 本未満になった場合の補正
            if e - s < K:
                s = max(0, end - (K - 1))
                e = s + K
                e = min(e, T)               # 念のため
                s = max(0, e - K)
            seq = np.asarray(flow_uv[s:e:1], dtype=np.float32)  # (K,2,H,W)
        else:
            # dilationあり：end を可能な限り含むように base を決定
            base = end - (K - 1) * d
            if base < 0:
                base = 0
            # インデックス列を作成（範囲内にクランプ）
            idxs = [base + i * d for i in range(K)]
            # 末尾が end を越えすぎる場合は（あり得る）、最後を end に近づける調整
            if idxs[-1] > end:
                shift = (idxs[-1] - end + d - 1) // d  # 何ステップ戻すか
                base = max(0, base - shift * d)
                idxs = [base + i * d for i in range(K)]
            # クリップ（T-1 を超えない）
            idxs = [min(T - 1, max(0, i)) for i in idxs]
            seq = np.asarray(flow_uv[idxs], dtype=np.float32)  # (K,2,H,W)

        # 念のため K 本保証
        if seq.shape[0] != K:
            # 最後の手当：end基準で連続K本を取る
            s = max(0, end - (K - 1))
            e = min(T, s + K)
            s = max(0, e - K)
            seq = np.asarray(flow_uv[s:e:1], dtype=np.float32)
            if seq.shape[0] != K:
                raise RuntimeError(f"Unable to slice K={K} frames (got {seq.shape[0]}), vid={vid}, "
                                f"start={start}, end={end}, T={T}, dilation={d}")

        target = np.array([x, y], dtype=np.float32)

        # サンプル重み（動きが強いと重く、弱くても0.5に下駄を履かせる）
        if self.weight_with_mag:
            w = min(self.mag_clip, max(0.5, mean_mag))
        else:
            w = 1.0

        return {
            "flow":   seq,                 # (K,2,H,W) float32
            "target": target,              # (2,)      float32
            "weight": np.float32(w),       # ()
            "video_id": vid,
            "end_idx": end,
        }
