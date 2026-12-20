#!/usr/bin/env python3
"""
Bloque C / DeepSeek Clinical Cortex — Simulador OPM-MEG de 128 Canales y Beamforming:
Modela el arreglo de 128 magnetometros de bombeo optico QuSpin Gen-3 (1 kHz,
sensibilidad < 10 fT/sqrt(Hz)) con filtrado espacial adaptativo (beamforming LCMV)
para estimar la potencia espectral en la banda beta (13-30 Hz) en la diana
cerebral con resolucion espacial de 2-3 mm, incluyendo inyeccion de fallos de
sensores y artefactos de movimiento.

Todas las magnitudes operan en unidades SI canonicas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OPMBeamformerResult:
    n_canales_totales: int
    n_canales_activos: int
    frecuencia_muestreo_hz: float
    potencia_beta_estimada: float
    potencia_beta_normalizada: float
    snr_db: float
    discriminacion_espacial_mm: float
    calidad_senal_ok: bool
    estado_sensores: str


def simular_opm_meg_128ch(
    nivel_beta_real: float = 0.60,
    n_canales: int = 128,
    fs_hz: float = 1000.0,
    duracion_s: float = 1.0,
    sensibilidad_t_rt_hz: float = 8.0e-15,
    fraccion_canales_caidos: float = 0.0,
    amplitud_artefacto_mov: float = 0.0,
    semilla: int = 42,
) -> OPMBeamformerResult:
    """
    Simula 1 segundo de registro multicanal (128 sensores QuSpin Gen-3 a 1 kHz),
    aplica beamforming espacial LCMV regularizado hacia la diana (r_target)
    rechazando interferencia cercana a 2.5 mm, y calcula la potencia en banda beta.
    """
    if n_canales <= 0 or fs_hz <= 0 or duracion_s <= 0:
        raise ValueError("n_canales, fs_hz y duracion_s deben ser positivos.")
    if not (0.0 <= fraccion_canales_caidos < 1.0):
        raise ValueError("fraccion_canales_caidos debe estar en [0.0, 1.0).")
    if nivel_beta_real < 0.0 or sensibilidad_t_rt_hz <= 0.0 or amplitud_artefacto_mov < 0.0:
        raise ValueError("Parametros fisicos de senal/ruido fuera de rango valido.")

    rng = np.random.default_rng(semilla)
    n_muestras = int(round(fs_hz * duracion_s))
    t = np.arange(n_muestras, dtype=np.float64) / fs_hz

    # Geometria sintetica de casco semiesferico (radio ~ 95 mm) con 128 sensores
    idx = np.arange(n_canales, dtype=np.float64)
    phi = np.pi * (3.0 - math.sqrt(5.0)) * idx
    z_norm = 0.15 + 0.85 * (idx / max(n_canales - 1, 1))
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z_norm ** 2))
    dirs_radiales = np.column_stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z_norm])
    pos_sensores = 0.095 * dirs_radiales

    # Diana en (0, 0, 45 mm) y fuente interferente cercana a 2.5 mm (2.5e-3 m)
    r_target = np.array([0.0, 0.0, 0.045])
    r_interf = np.array([0.0025, 0.0, 0.045])
    separacion_mm = float(np.linalg.norm(r_interf - r_target) * 1e3)

    # Lead-field dipolar magnetostatico (producto vectorial momento x r proyectado en sensor)
    def lead_field(pos_fuente: np.ndarray, momento: np.ndarray) -> np.ndarray:
        r_vec = pos_sensores - pos_fuente[None, :]
        dist = np.linalg.norm(r_vec, axis=1)
        b_vec = np.cross(momento[None, :], r_vec) / np.maximum(dist[:, None] ** 3, 1e-6)
        proj = np.sum(b_vec * dirs_radiales, axis=1)
        return proj / max(float(np.linalg.norm(proj)), 1e-12)

    a_target = lead_field(r_target, np.array([1.0, 0.0, 0.0]))
    a_interf = lead_field(r_interf, np.array([0.0, 1.0, 0.0]))

    # Senal neuronal en banda beta (20 Hz) + interferencia cortical cercana (17 Hz)
    amp_base_t = 3.5e-13  # 350 fT equivalente en arreglo
    s_target = math.sqrt(max(nivel_beta_real, 0.0)) * amp_base_t * np.sin(2.0 * math.pi * 20.0 * t)
    s_interf = 0.85 * amp_base_t * np.sin(2.0 * math.pi * 17.0 * t + 0.7)

    # Ruido cuantico de sensores (< 10 fT/sqrt(Hz))
    sigma_ruido = sensibilidad_t_rt_hz * math.sqrt(fs_hz / 2.0)
    ruido_sensores = rng.normal(0.0, sigma_ruido, size=(n_canales, n_muestras))

    # Artefacto de movimiento de baja frecuencia (modo comun)
    artefacto = np.zeros((n_canales, n_muestras), dtype=np.float64)
    if amplitud_artefacto_mov > 0.0:
        onda_mov = amplitud_artefacto_mov * amp_base_t * np.sin(2.0 * math.pi * 3.5 * t)
        artefacto += onda_mov[None, :]

    datos = np.outer(a_target, s_target) + np.outer(a_interf, s_interf) + ruido_sensores + artefacto

    # Simulacion de canales caidos / desconectados
    n_caidos = int(round(n_canales * fraccion_canales_caidos))
    activos = np.ones(n_canales, dtype=bool)
    if n_caidos > 0:
        caidos_idx = rng.choice(n_canales, size=n_caidos, replace=False)
        activos[caidos_idx] = False
        datos[caidos_idx, :] = 0.0

    n_activos = int(np.sum(activos))
    if n_activos < max(16, int(0.60 * n_canales)):
        return OPMBeamformerResult(
            n_canales_totales=n_canales,
            n_canales_activos=n_activos,
            frecuencia_muestreo_hz=fs_hz,
            potencia_beta_estimada=0.0,
            potencia_beta_normalizada=1.0,
            snr_db=-20.0,
            discriminacion_espacial_mm=separacion_mm,
            calidad_senal_ok=False,
            estado_sensores="FALLO_CRITICO_SENSORES",
        )

    # Beamformer LCMV regularizado sobre canales activos
    d_act = datos[activos, :]
    a_t = a_target[activos]
    a_t = a_t / np.linalg.norm(a_t)

    cov = (d_act @ d_act.T) / n_muestras
    reg = 5e-2 * float(np.trace(cov) / n_activos)
    cov_reg = cov + reg * np.eye(n_activos)
    w_raw = np.linalg.solve(cov_reg, a_t)
    w = w_raw / float(a_t @ w_raw)

    s_reconstruida = w @ d_act

    # Espectro de potencia en banda beta (13-30 Hz)
    freqs = np.fft.rfftfreq(n_muestras, d=1.0 / fs_hz)
    psd = (np.abs(np.fft.rfft(s_reconstruida)) ** 2) / (n_muestras ** 2)
    mask_beta = (freqs >= 13.0) & (freqs <= 30.0)
    pot_beta = float(np.sum(psd[mask_beta]))

    pot_ref = 0.25 * (amp_base_t ** 2)
    beta_norm = float(pot_beta / max(pot_ref, 1e-35))

    mask_fuera = (freqs >= 40.0) & (freqs <= 120.0)
    pot_ruido = float(np.mean(psd[mask_fuera])) * max(int(np.sum(mask_beta)), 1)
    snr_db = 10.0 * math.log10(max(pot_beta, 1e-35) / max(pot_ruido, 1e-35))

    calidad_ok = (snr_db >= 6.0) and (n_caidos <= int(0.25 * n_canales))
    estado = "NOMINAL_128CH" if n_caidos == 0 else "DEGRADADO_TOLERANTE"
    if not calidad_ok:
        estado = "ALERTA_BAJA_CALIDAD"

    return OPMBeamformerResult(
        n_canales_totales=n_canales,
        n_canales_activos=n_activos,
        frecuencia_muestreo_hz=fs_hz,
        potencia_beta_estimada=pot_beta,
        potencia_beta_normalizada=beta_norm,
        snr_db=snr_db,
        discriminacion_espacial_mm=separacion_mm,
        calidad_senal_ok=calidad_ok,
        estado_sensores=estado,
    )


if __name__ == "__main__":
    res_nom = simular_opm_meg_128ch(nivel_beta_real=0.55)
    res_deg = simular_opm_meg_128ch(nivel_beta_real=0.55, fraccion_canales_caidos=0.20)
    print("=== SIMULADOR OPM-MEG 128 CANALES + BEAMFORMING ===")
    print(f"Nominal (128/128 ch) -> Beta norm={res_nom.potencia_beta_normalizada:.3f} | SNR={res_nom.snr_db:.1f} dB | Estado={res_nom.estado_sensores}")
    print(f"Degradado (20% caidos) -> Beta norm={res_deg.potencia_beta_normalizada:.3f} | SNR={res_deg.snr_db:.1f} dB | Estado={res_deg.estado_sensores}")
