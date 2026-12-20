#!/usr/bin/env python3
"""
Bloque D / DeepSeek Clinical Cortex — Modulo 1 (Gemelo Digital):
Prototipo 2D en unidades SI de la ecuacion de onda acustica heterogenea:
  d^2P/dt^2 = c(r)^2 * nabla^2(P) - alpha(r) * dP/dt

Modela la propagacion desde una lente plana de metamaterial (z = 4 mm),
atravesando acoplamiento acuoso, hueso craneal y tejido cerebral hasta un
foco profundo (z_f = 50 mm, dentro del rango 30-80 mm de NeuroGlyQ), y
acopla la presion pico focal resultante al simulador de Rayleigh-Plesset.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class DigitalTwinWaveResult:
    x_m: np.ndarray
    z_m: np.ndarray
    p_rms_pa: np.ndarray
    p_peak_pa: np.ndarray
    c_map_m_s: np.ndarray
    frecuencia_hz: float
    foco_objetivo_m: float
    foco_real_z_m: float
    ancho_focal_fwhm_m: float
    presion_pico_focal_pa: float
    atenuacion_craneo_pct: float


def simular_onda_heterogenea_2d(
    frecuencia_hz: float = 2.2e5,
    z_foco_m: float = 0.050,
    presion_fuente_pa: float = 3.0e5,
    dx_m: float = 5.0e-4,
    n_ciclos: int = 16,
) -> DigitalTwinWaveResult:
    """
    Resuelve la ecuacion de onda heterogenea 2D por diferencias finitas (FDTD)
    en unidades SI canonicas sobre un corte sagital simplificado:
      - Acoplamiento (z < 10 mm): c = 1480 m/s
      - Craneo (10 mm <= z < 18 mm): c = 2800 m/s, alta atenuacion
      - Tejido cerebral (z >= 18 mm): c = 1540 m/s, atenuacion tisular
    """
    if frecuencia_hz <= 0 or z_foco_m <= 0 or presion_fuente_pa <= 0:
        raise ValueError("Frecuencia, profundidad focal y presion deben ser > 0.")

    # Dominio: x in [-40, 40] mm, z in [0, 90] mm
    x_m = np.arange(-0.040, 0.040 + dx_m * 0.5, dx_m)
    z_m = np.arange(0.0, 0.090 + dx_m * 0.5, dx_m)
    nx, nz = len(x_m), len(z_m)
    Z, X = np.meshgrid(z_m, x_m, indexing="ij")  # shape (nz, nx)

    # Mapa heterogeneo de velocidad del sonido c(r) [m/s] y amortiguamiento alpha(r) [s^-1]
    c_map = np.full((nz, nx), 1540.0, dtype=np.float64)
    alpha_map = np.full((nz, nx), 2.5e3, dtype=np.float64)  # tejido cerebral (~0.7 dB/cm)

    mask_agua = Z < 0.010
    mask_craneo = (Z >= 0.010) & (Z < 0.018)

    c_map[mask_agua] = 1480.0
    alpha_map[mask_agua] = 2.0e3

    c_map[mask_craneo] = 2800.0
    alpha_map[mask_craneo] = 1.4e5  # fuerte atenuacion osea

    # Capa absorbente perimetral (sponge layer) para evitar reflexiones artificiales
    margen = 14
    sponge = np.zeros((nz, nx), dtype=np.float64)
    for k in range(margen):
        w = 4.5e5 * ((margen - k) / margen) ** 2
        sponge[k, :] = np.maximum(sponge[k, :], w)
        sponge[-1 - k, :] = np.maximum(sponge[-1 - k, :], w)
        sponge[:, k] = np.maximum(sponge[:, k], w)
        sponge[:, -1 - k] = np.maximum(sponge[:, -1 - k], w)
    alpha_total = alpha_map + sponge

    # Paso temporal por criterio de estabilidad CFL (Courant-Friedrichs-Lewy)
    c_max = float(np.max(c_map))
    dt = 0.45 * dx_m / (c_max * math.sqrt(2.0))
    t_total = n_ciclos / frecuencia_hz
    n_steps = int(math.ceil(t_total / dt))

    # Emisor plano de metamaterial en z0 = 4 mm, apertura x in [-26, 26] mm
    iz_src = int(round(0.004 / dx_m))
    src_mask = np.abs(x_m) <= 0.032
    x_src = x_m[src_mask]
    z_src = z_m[iz_src]

    # Perfil de fase compensado para enfocar en (0, z_foco_m)
    dist_src = np.sqrt(x_src ** 2 + (z_foco_m - z_src) ** 2)
    dist_min = z_foco_m - z_src
    c_ef = 1620.0  # velocidad efectiva promedio agua + craneo + cerebro
    retardos_s = (dist_src - dist_min) / c_ef
    t_max_ret = float(np.max(retardos_s))
    # Ventana de apodizacion (Hann) para reducir lobulos laterales
    apod = 0.75 + 0.25 * np.cos(math.pi * x_src / 0.032)

    p_prev = np.zeros((nz, nx), dtype=np.float64)
    p_curr = np.zeros((nz, nx), dtype=np.float64)
    p_next = np.zeros((nz, nx), dtype=np.float64)

    p_sq_acc = np.zeros((nz, nx), dtype=np.float64)
    p_peak = np.zeros((nz, nx), dtype=np.float64)
    measure_start = int(0.55 * n_steps)
    measure_count = 0

    c2_dt2_dx2 = (c_map ** 2) * (dt ** 2) / (dx_m ** 2)
    damp = alpha_total * dt

    for step in range(n_steps):
        t = step * dt
        lap = (
            p_curr[2:, 1:-1]
            + p_curr[:-2, 1:-1]
            + p_curr[1:-1, 2:]
            + p_curr[1:-1, :-2]
            - 4.0 * p_curr[1:-1, 1:-1]
        )
        p_next[1:-1, 1:-1] = (
            2.0 * p_curr[1:-1, 1:-1]
            - p_prev[1:-1, 1:-1]
            + c2_dt2_dx2[1:-1, 1:-1] * lap
            - damp[1:-1, 1:-1] * (p_curr[1:-1, 1:-1] - p_prev[1:-1, 1:-1])
        )

        # Inyeccion de la onda focalizada desde la lente de metamaterial
        t_local = t - (t_max_ret - retardos_s)
        activo = t_local >= 0.0
        env = np.where(activo, np.minimum(1.0, t_local * frecuencia_hz / 2.0), 0.0)
        p_next[iz_src, src_mask] += (
            0.017 * presion_fuente_pa * apod * env * np.sin(2.0 * math.pi * frecuencia_hz * t_local)
        )

        p_prev, p_curr, p_next = p_curr, p_next, p_prev

        if step >= measure_start:
            p_sq_acc += p_curr ** 2
            p_peak = np.maximum(p_peak, np.abs(p_curr))
            measure_count += 1

    p_rms = np.sqrt(p_sq_acc / max(measure_count, 1))

    # Analizar region cerebral (z >= 20 mm) para localizar el foco real y su ancho FWHM
    iz_brain = int(round(0.020 / dx_m))
    iz_end = nz - margen
    ix_center = int(np.argmin(np.abs(x_m)))

    perfil_axial = p_peak[iz_brain:iz_end, ix_center]
    iz_peak_rel = int(np.argmax(perfil_axial))
    iz_peak = iz_brain + iz_peak_rel
    foco_real_z = float(z_m[iz_peak])
    p_focal_max = float(p_peak[iz_peak, ix_center])

    # Ancho lateral FWHM a la mitad de la presion maxima (o intensidad) en el plano focal
    perfil_lat = p_peak[iz_peak, margen:-margen]
    half_val = 0.5 * p_focal_max
    above = np.where(perfil_lat >= half_val)[0]
    fwhm_m = float((above[-1] - above[0] + 1) * dx_m) if len(above) > 0 else 0.0

    # Atenuacion al cruzar el craneo (comparando antes vs despues del hueso en el eje)
    p_pre_craneo = float(np.max(p_peak[int(0.006 / dx_m):int(0.010 / dx_m), ix_center]))
    p_post_craneo = float(p_peak[int(0.019 / dx_m), ix_center])
    atenuacion_pct = max(0.0, (1.0 - p_post_craneo / max(p_pre_craneo, 1.0)) * 100.0)

    return DigitalTwinWaveResult(
        x_m=x_m,
        z_m=z_m,
        p_rms_pa=p_rms,
        p_peak_pa=p_peak,
        c_map_m_s=c_map,
        frecuencia_hz=frecuencia_hz,
        foco_objetivo_m=z_foco_m,
        foco_real_z_m=foco_real_z,
        ancho_focal_fwhm_m=fwhm_m,
        presion_pico_focal_pa=p_focal_max,
        atenuacion_craneo_pct=atenuacion_pct,
    )


if __name__ == "__main__":
    res = simular_onda_heterogenea_2d(frecuencia_hz=2.2e5, z_foco_m=0.050)
    print("=== GEMELO DIGITAL 2D: PROPAGACION ACUSTICA HETEROGENEA ===")
    print(f"Frecuencia: {res.frecuencia_hz / 1e3:.0f} kHz | Foco objetivo: {res.foco_objetivo_m * 1e3:.1f} mm")
    print(f"Foco real alcanzado: {res.foco_real_z_m * 1e3:.1f} mm | FWHM lateral: {res.ancho_focal_fwhm_m * 1e3:.2f} mm")
    print(f"Atenuacion transcraneal en eje: {res.atenuacion_craneo_pct:.1f}%")
    print(f"Presion pico en el foco: {res.presion_pico_focal_pa / 1e6:.3f} MPa")

    # Acoplamiento directo con el simulador de Rayleigh-Plesset (si esta disponible)
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from src.chem_bio_meta.rayleigh_plesset_meta import simular_rayleigh_plesset

        bubble = simular_rayleigh_plesset(
            r0_m=1.5e-6,
            frecuencia_hz=res.frecuencia_hz,
            presion_acustica_pa=res.presion_pico_focal_pa,
        )
        print(
            f"Acoplamiento Rayleigh-Plesset -> R_max/R0={bubble.expansion_relativa:.3f}, "
            f"MI={bubble.indice_mecanico_estimado:.3f}, estable={bubble.seguro_cavitacion_estable}"
        )
    except ImportError:
        pass
