# Optical Flow GRU Gaze Estimation

## 概要
本プロジェクトは光フロー系列を入力とする視線推定モデル[`datasets.flow_gaze_dataset.FlowGazeDataset`](datasets/flow_gaze_dataset.py)と[`models.flow_gru.FlowGRU`](models/flow_gru.py)の学習・評価を行います。メインスクリプトは[train.py](train.py)です。

## セットアップ
```bash
python -m venv .venv
source .venv/bin/activate  # Windows は .venv\Scripts\activate
pip install -r docs/requirements.txt
```

## データ準備
1. 光フロー(npz/npy)と視線ラベルを[data/](data)以下に配置します。  
2. スプリット設定([configs/train.yaml](configs/train.yaml))を調整したうえで、インデックスを作成します。
   ```bash
   python scripts/build_index.py \
       --flow-dir data/precomputed/flow \
       --labels-dir data/raw \
       --split-config configs/train.yaml \
       --out-dir data/data2/index
   ```

## 学習
```bash
python train.py \
    --config configs/train.yaml \
    --outdir outputs/run_$(date +%Y%m%d_%H%M%S)
```
チェックポイント再開は `--resume-path` または `--auto-resume` を使用してください。

## 実験管理
- 実験結果・メトリクスは[outputs/](outputs)と[runs/](runs)に保存されます。
- プロトコルと仕様は[docs/EXP_protocol.md](docs/EXP_protocol.md)、[docs/SPEC_model.md](docs/SPEC_model.md)、[docs/SPEC_preprocessing.md](docs/SPEC_preprocessing.md)を参照してください。