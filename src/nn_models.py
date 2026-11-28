from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-x_clip))


class NumpyResNetInference:
    """Zero-PyTorch pure-NumPy inference engine for GPU-trained PyTorch Tabular ResNet."""

    def __init__(self, weights_dict: Dict[str, np.ndarray]):
        self.w = weights_dict

    def _forward_one(self, X_num: np.ndarray, X_cat: np.ndarray, prefix: str) -> np.ndarray:
        mean = self.w[f"{prefix}scaler_mean"]
        std = self.w[f"{prefix}scaler_std"]
        x_clean = np.where(np.isfinite(X_num), X_num, mean)
        xn = np.clip((x_clean - mean) / std, -8.0, 8.0)

        parts = [xn]
        n_cats = int(self.w[f"{prefix}n_cats"][0])
        for c in range(n_cats):
            emb = self.w[f"{prefix}emb_{c}"]
            idx = np.clip(X_cat[:, c].astype(np.int64), 0, emb.shape[0] - 1)
            parts.append(emb[idx])
        h = np.concatenate(parts, axis=1)

        # Input projection
        h = h @ self.w[f"{prefix}in_w"].T + self.w[f"{prefix}in_b"]
        h = _silu(_layer_norm(h, self.w[f"{prefix}in_ln_w"], self.w[f"{prefix}in_ln_b"]))

        # 2 Residual blocks
        for b in range(2):
            r = _layer_norm(h, self.w[f"{prefix}b{b}_ln1_w"], self.w[f"{prefix}b{b}_ln1_b"])
            r = _silu(r)
            r = r @ self.w[f"{prefix}b{b}_fc1_w"].T + self.w[f"{prefix}b{b}_fc1_b"]
            r = _layer_norm(r, self.w[f"{prefix}b{b}_ln2_w"], self.w[f"{prefix}b{b}_ln2_b"])
            r = _silu(r)
            r = r @ self.w[f"{prefix}b{b}_fc2_w"].T + self.w[f"{prefix}b{b}_fc2_b"]
            h = h + r

        h = _layer_norm(h, self.w[f"{prefix}out_ln_w"], self.w[f"{prefix}out_ln_b"])
        h = _silu(h)
        out = (h @ self.w[f"{prefix}out_w"].T + self.w[f"{prefix}out_b"]).squeeze(-1)
        return out

    def predict(self, X_num: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
        n_folds = int(self.w["n_folds"][0])
        preds = [self._forward_one(X_num, X_cat, f"f{f}_") for f in range(n_folds)]
        return np.mean(preds, axis=0)


def save_torch_fold_to_dict(
    store: Dict[str, np.ndarray],
    prefix: str,
    model,
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    """Extract weights from a trained PyTorch TabularResNet into pure NumPy arrays."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    store[f"{prefix}scaler_mean"] = mean.astype(np.float32)
    store[f"{prefix}scaler_std"] = std.astype(np.float32)
    n_cats = len(model.embs)
    store[f"{prefix}n_cats"] = np.array([n_cats], dtype=np.int32)
    for c in range(n_cats):
        store[f"{prefix}emb_{c}"] = sd[f"embs.{c}.weight"]

    store[f"{prefix}in_w"] = sd["in_proj.weight"]
    store[f"{prefix}in_b"] = sd["in_proj.bias"]
    store[f"{prefix}in_ln_w"] = sd["in_ln.weight"]
    store[f"{prefix}in_ln_b"] = sd["in_ln.bias"]

    for b in range(2):
        store[f"{prefix}b{b}_ln1_w"] = sd[f"blocks.{b}.ln1.weight"]
        store[f"{prefix}b{b}_ln1_b"] = sd[f"blocks.{b}.ln1.bias"]
        store[f"{prefix}b{b}_fc1_w"] = sd[f"blocks.{b}.fc1.weight"]
        store[f"{prefix}b{b}_fc1_b"] = sd[f"blocks.{b}.fc1.bias"]
        store[f"{prefix}b{b}_ln2_w"] = sd[f"blocks.{b}.ln2.weight"]
        store[f"{prefix}b{b}_ln2_b"] = sd[f"blocks.{b}.ln2.bias"]
        store[f"{prefix}b{b}_fc2_w"] = sd[f"blocks.{b}.fc2.weight"]
        store[f"{prefix}b{b}_fc2_b"] = sd[f"blocks.{b}.fc2.bias"]

    store[f"{prefix}out_ln_w"] = sd["out_ln.weight"]
    store[f"{prefix}out_ln_b"] = sd["out_ln.bias"]
    store[f"{prefix}out_w"] = sd["out_head.weight"]
    store[f"{prefix}out_b"] = sd["out_head.bias"]
