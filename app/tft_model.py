"""
app/tft_model.py
================
TFT-lite：LSTM + Multi-head Self-Attention 時間序列股票打分模型。

架構（受 Temporal Fusion Transformer 啟發的輕量實現）:

  Input [B, T, F]
      ↓
  LSTM Encoder [B, T, H]          # 捕捉時序動態
      ↓
  Multi-head Self-Attention       # 識別重要時間步
  + 殘差連接 + LayerNorm [B, T, H]
      ↓
  取最後時間步 [B, H]             # 代表「現在」的狀態
      ↓
  GLU Gate [B, H]                 # 選擇性過濾資訊
  + LayerNorm
      ↓
  Dense → Score [B]               # 預測相對報酬分數

符號說明:
  B = batch_size
  T = seq_len（序列長度，預設 30 交易日）
  F = input_size（特徵數，預設 17）
  H = hidden_size（LSTM 隱藏單元，預設 64）

依賴: torch（選配）— 若未安裝則所有函式拋出 ImportError。
安裝: pip install 'tw-stock-recommender[tft]'
"""
from __future__ import annotations

from loguru import logger

# ── PyTorch 可用性檢查 ─────────────────────────────────────────────

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _require_torch() -> None:
    """若 PyTorch 未安裝則拋出帶有安裝說明的 ImportError。"""
    if not TORCH_AVAILABLE:
        raise ImportError(
            "TFT 模型需要 PyTorch。\n"
            "請執行：pip install 'tw-stock-recommender[tft]'\n"
            "或：pip install torch"
        )


# ── TFTLite 模型 ──────────────────────────────────────────────────

if TORCH_AVAILABLE:

    class TFTLite(nn.Module):
        """
        TFT-lite：LSTM 編碼器 + Multi-head Self-Attention + GLU 輸出頭。

        Args:
            input_size:  每個時間步的特徵數（等於 TFT_FEATURE_COLS 長度）
            hidden_size: LSTM 隱藏單元數（預設 64）
            num_layers:  LSTM 堆疊層數（預設 2）
            num_heads:   Self-Attention 頭數（需整除 hidden_size，預設 4）
            dropout:     Dropout 比率（預設 0.1；推理時設 0.0）
        """

        def __init__(
            self,
            input_size: int,
            hidden_size: int = 64,
            num_layers: int = 2,
            num_heads: int = 4,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()

            # ── LSTM 編碼器 ──────────────────────────────────────
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )

            # ── Multi-head Self-Attention ─────────────────────────
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm1 = nn.LayerNorm(hidden_size)
            self.dropout = nn.Dropout(dropout)

            # ── GLU 閘控層（Gated Linear Unit）───────────────────
            # 讓模型學習「選擇性」保留 LSTM 輸出的哪些維度
            self.gate_linear = nn.Linear(hidden_size, hidden_size)
            self.gate_act    = nn.Sigmoid()
            self.norm2       = nn.LayerNorm(hidden_size)

            # ── 預測頭 ────────────────────────────────────────────
            self.head = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            """
            Args:
                x: shape [B, T, F]，B=batch_size, T=seq_len, F=input_size

            Returns:
                score: shape [B]，預測的相對表現分數（未正規化）
            """
            # ── LSTM 編碼（含時序動態）────────────────────────────
            lstm_out, _ = self.lstm(x)          # [B, T, H]

            # ── Self-Attention（識別重要時間步）＋殘差連接 ──────────
            attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
            out = self.norm1(lstm_out + self.dropout(attn_out))  # [B, T, H]

            # ── 取最後時間步（「現在」的狀態）────────────────────────
            out = out[:, -1, :]                 # [B, H]

            # ── GLU 閘控 ──────────────────────────────────────────
            gated = out * self.gate_act(self.gate_linear(out))  # [B, H]
            out = self.norm2(gated)             # [B, H]

            # ── 輸出分數 ──────────────────────────────────────────
            return self.head(out).squeeze(-1)   # [B]

else:
    # Placeholder when PyTorch is not installed
    class TFTLite:  # type: ignore[no-redef]
        """Stub class — torch 未安裝時使用，任何操作都拋出 ImportError。"""

        def __init__(self, *args, **kwargs) -> None:
            _require_torch()


# ── Utility ──────────────────────────────────────────────────────

def count_parameters(model: "TFTLite") -> int:
    """計算模型可訓練參數總數。"""
    _require_torch()
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
