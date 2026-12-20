#!/usr/bin/env python3
"""
Bloque D / DeepSeek Clinical Cortex — Segmentacion Volumetrica CNN 3D:
Prototipo de red neuronal convolucional 3D (CNN 3D) para segmentar
volumenes de resonancia magnetica T1 MPRAGE en mapas acusticos heterogeneos
en unidades SI:
  - Clase 0: Acoplamiento / LCR (c = 1480 m/s, alpha = 2.0e3 s^-1)
  - Clase 1: Hueso craneal      (c = 2800 m/s, alpha = 1.4e5 s^-1)
  - Clase 2: Tejido cerebral    (c = 1540 m/s, alpha = 2.5e3 s^-1)

Usa PyTorch (NeuroGlyQCNN3D) cuando esta instalado y conmuta automaticamente
a un backend convolucional 3D en NumPy puro si PyTorch no esta disponible
(por ejemplo, en Python 3.15 o entornos CI ligeros).

Nota de evidencia [MODELO / SINTETICO]:
La validacion local entrena y evalua sobre volumenes fantasma sinteticos 3D.
El entrenamiento clinico real requiere descargar volumenes T1 MPRAGE / rs-fMRI
(>10,000 sujetos en repositorios publicos como OpenNeuro o IXI) en un PC/GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass(frozen=True)
class AcousticMaps3D:
    labels: np.ndarray        # (D, H, W) int64 en {0, 1, 2}
    c_map_m_s: np.ndarray     # (D, H, W) float64 [m/s]
    alpha_map_s_1: np.ndarray # (D, H, W) float64 [s^-1]


if HAS_TORCH:

    class NeuroGlyQCNN3D(nn.Module):
        """Arquitectura CNN 3D compacta para segmentacion tisular T1 MPRAGE."""

        def __init__(self, in_channels: int = 1, num_classes: int = 3, base_ch: int = 12) -> None:
            super().__init__()
            self.enc1 = nn.Sequential(
                nn.Conv3d(in_channels, base_ch, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_ch),
                nn.ReLU(inplace=True),
                nn.Conv3d(base_ch, base_ch, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_ch),
                nn.ReLU(inplace=True),
            )
            self.enc2 = nn.Sequential(
                nn.MaxPool3d(2),
                nn.Conv3d(base_ch, base_ch * 2, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_ch * 2),
                nn.ReLU(inplace=True),
            )
            self.dec1 = nn.Sequential(
                nn.Conv3d(base_ch * 3, base_ch, kernel_size=3, padding=1),
                nn.BatchNorm3d(base_ch),
                nn.ReLU(inplace=True),
            )
            self.head = nn.Conv3d(base_ch, num_classes, kernel_size=1)

        def forward(self, x: Any) -> Any:
            h1 = self.enc1(x)
            h2 = self.enc2(h1)
            h2_up = F.interpolate(h2, size=h1.shape[2:], mode="trilinear", align_corners=False)
            out = self.dec1(torch.cat([h1, h2_up], dim=1))
            return self.head(out)


def generar_fantoma_t1_3d(
    shape: Tuple[int, int, int] = (24, 24, 24),
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Genera un volumen T1 MPRAGE sintetico (normalizado [0, 1]) y su mascara
    real de 3 capas (0: exterior/LCR, 1: craneo cortical, 2: cerebro).
    """
    rng = np.random.default_rng(seed)
    d, h, w = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, d),
        np.linspace(-1.0, 1.0, h),
        np.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    r_ell = np.sqrt((xx / 0.85) ** 2 + (yy / 0.80) ** 2 + (zz / 0.88) ** 2)
    labels = np.zeros(shape, dtype=np.int64)
    labels[(r_ell >= 0.65) & (r_ell <= 0.84)] = 1  # hueso craneal
    labels[r_ell < 0.65] = 2                        # tejido cerebral

    t1 = np.full(shape, 0.08, dtype=np.float32)
    t1[labels == 1] = 0.24
    t1[labels == 2] = 0.78
    t1 += rng.normal(0.0, 0.04, size=shape).astype(np.float32)
    t1 = np.clip(t1, 0.0, 1.0)
    return t1, labels


def etiquetas_a_mapas_acusticos(labels: np.ndarray) -> AcousticMaps3D:
    """Convierte etiquetas segmentadas {0, 1, 2} a mapas fisicos c(r) y alpha(r) en SI."""
    c_map = np.full(labels.shape, 1480.0, dtype=np.float64)
    alpha_map = np.full(labels.shape, 2.0e3, dtype=np.float64)

    mask_skull = labels == 1
    mask_brain = labels == 2
    c_map[mask_skull] = 2800.0
    alpha_map[mask_skull] = 1.4e5
    c_map[mask_brain] = 1540.0
    alpha_map[mask_brain] = 2.5e3
    return AcousticMaps3D(labels=labels, c_map_m_s=c_map, alpha_map_s_1=alpha_map)


def _extraer_features_3d_numpy(vol: np.ndarray) -> np.ndarray:
    """
    Extrae caracteristicas convolucionales 3D locales (intensidad, media 3x3x3,
    gradiente espacial y radio normalizado) en NumPy puro.
    """
    pad = np.pad(vol, 1, mode="edge")
    media_3x3x3 = np.zeros_like(vol, dtype=np.float64)
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                media_3x3x3 += pad[
                    dz : dz + vol.shape[0],
                    dy : dy + vol.shape[1],
                    dx : dx + vol.shape[2],
                ]
    media_3x3x3 /= 27.0

    gx = np.abs(pad[1:-1, 1:-1, 2:] - pad[1:-1, 1:-1, :-2]) * 0.5
    gy = np.abs(pad[1:-1, 2:, 1:-1] - pad[1:-1, :-2, 1:-1]) * 0.5
    gz = np.abs(pad[2:, 1:-1, 1:-1] - pad[:-2, 1:-1, 1:-1]) * 0.5
    grad = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)

    d, h, w = vol.shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, d),
        np.linspace(-1.0, 1.0, h),
        np.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    r_norm = np.sqrt(xx ** 2 + yy ** 2 + zz ** 2)

    feats = np.stack(
        [
            np.ones_like(vol, dtype=np.float64),
            vol.astype(np.float64),
            media_3x3x3,
            grad,
            r_norm,
            r_norm ** 2,
        ],
        axis=-1,
    )
    return feats.reshape(-1, 6)


def _entrenar_numpy_fallback(
    epochs: int,
    shape: Tuple[int, int, int],
    seed: int,
) -> Tuple[float, AcousticMaps3D]:
    """Entrena un clasificador convolucional 3D softmax en NumPy puro."""
    vols = [generar_fantoma_t1_3d(shape=shape, seed=seed + i) for i in range(4)]
    X = np.concatenate([_extraer_features_3d_numpy(v[0]) for v in vols], axis=0)
    y = np.concatenate([v[1].ravel() for v in vols], axis=0)

    n_classes = 3
    Y_onehot = np.eye(n_classes, dtype=np.float64)[y]
    W = np.zeros((X.shape[1], n_classes), dtype=np.float64)

    lr = 1.2
    n_iter = max(30, epochs * 3)
    for _ in range(n_iter):
        logits = X @ W
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        grad_w = (X.T @ (probs - Y_onehot)) / len(X)
        W -= lr * grad_w

    x_test, y_test = generar_fantoma_t1_3d(shape=shape, seed=seed + 99)
    X_test = _extraer_features_3d_numpy(x_test)
    pred = np.argmax(X_test @ W, axis=1).reshape(shape)
    acc = float(np.mean(pred == y_test))
    return acc, etiquetas_a_mapas_acusticos(pred)


def entrenar_y_evaluar_prototipo(
    epochs: int = 25,
    shape: Tuple[int, int, int] = (24, 24, 24),
    seed: int = 42,
    forzar_numpy: bool = False,
) -> Tuple[float, AcousticMaps3D]:
    """Entrena el prototipo 3D sobre fantomas sinteticos y devuelve exactitud y mapa SI."""
    if epochs <= 0:
        raise ValueError("epochs debe ser > 0.")

    if not HAS_TORCH or forzar_numpy:
        return _entrenar_numpy_fallback(epochs=epochs, shape=shape, seed=seed)

    torch.manual_seed(seed)
    model = NeuroGlyQCNN3D(in_channels=1, num_classes=3, base_ch=12)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)

    vols = [generar_fantoma_t1_3d(shape=shape, seed=seed + i) for i in range(4)]
    x_batch = torch.from_numpy(np.stack([v[0] for v in vols])[:, None, ...])
    y_batch = torch.from_numpy(np.stack([v[1] for v in vols]))

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x_batch)
        loss = F.cross_entropy(logits, y_batch)
        loss.backward()
        opt.step()

    model.eval()
    x_test, y_test = generar_fantoma_t1_3d(shape=shape, seed=seed + 99)
    with torch.no_grad():
        pred = model(torch.from_numpy(x_test[None, None, ...])).argmax(dim=1).squeeze(0).numpy()

    acc = float(np.mean(pred == y_test))
    mapas = etiquetas_a_mapas_acusticos(pred)
    return acc, mapas


if __name__ == "__main__":
    backend = "PyTorch CNN 3D" if HAS_TORCH else "NumPy Conv3D Fallback"
    acc, mapas = entrenar_y_evaluar_prototipo()
    print(f"=== PROTOTIPO CNN 3D ({backend}: T1 MPRAGE -> MAPA ACUSTICO SI) ===")
    print(f"Exactitud en fantoma sintetico 3D: {acc * 100:.2f}%")
    print(f"Rango c(r): [{mapas.c_map_m_s.min():.0f}, {mapas.c_map_m_s.max():.0f}] m/s")
    print(f"Volumen segmentado: {mapas.labels.shape} voxels")
