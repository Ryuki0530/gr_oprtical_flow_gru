# models/flow_gru.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class FlowEmbeddingCNN(nn.Module):
    def __init__(self, in_channels=2, emb_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, stride=2, padding=2),  # 112->56
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),           # 56->28
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),           # 28->14
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),          # 14->7
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)                              # -> (B,128,1,1)
        )
        self.proj = nn.Linear(128, emb_dim)

    def forward(self, x):  # x: (B,2,H,W)
        h = self.net(x).flatten(1)  # (B,128)
        return self.proj(h)         # (B,emb_dim)

class FlowGRURegressor(nn.Module):
    def __init__(self, emb_dim=128, hidden=256, num_layers=1, dropout=0.1):
        super().__init__()
        self.embedder = FlowEmbeddingCNN(in_channels=2, emb_dim=emb_dim)
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0 if num_layers==1 else dropout
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden, 2)
        )

    def forward(self, x):  # x: (B,K,2,H,W)
        B, K, C, H, W = x.shape
        x = x.view(B*K, C, H, W)
        e = self.embedder(x)          # (B*K, emb_dim)
        e = e.view(B, K, -1)          # (B,K,emb_dim)
        out, h_n = self.gru(e)        # out:(B,K,Hd)  h_n:(L,B,Hd)
        last = out[:, -1, :]          # (B,Hd)
        pred = torch.sigmoid(self.head(last))  # (B,2) in [0,1]
        return pred
