#!/usr/bin/env python3
"""
Bloque D / DeepSeek Clinical Cortex — Simulacion End-to-End de Sesion Clinica:
Acopla en secuencia los tres niveles fisicos-computacionales de NeuroGlyQ:
  1) Gemelo Digital 3D + NSGA-III (planificacion focal transcraneal a 220 kHz, 50 mm)
  2) Rayleigh-Plesset capilar (8 um) con esfuerzo cortante y liberacion TRP
  3) Controlador MPC + OPM-MEG en lazo cerrado (banda beta y topes ISO 60601-2-62)

Todas las magnitudes operan en unidades SI canonicas.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

# Compatibilidad tanto dentro del repositorio (src/...) como en ejecucion plana
_HERE = Path(__file__).resolve()
for _cand in [_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent, Path("/workspace/artifacts")]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

try:
    from src.algorithms.digital_twin_3d_nsga3 import DigitalTwin3DResult, optimizar_nsga3_gemelo_3d
    from src.chem_bio_meta.rayleigh_plesset_trp_thermal import CoupledBubbleResult, simular_burbuja_acoplada
    from src.algorithms.mpc_opm_controller import calcular_presion_max_segura_pa
except ImportError:
    from digital_twin_3d_nsga3 import DigitalTwin3DResult, optimizar_nsga3_gemelo_3d
    from rayleigh_plesset_trp_thermal import CoupledBubbleResult, simular_burbuja_acoplada

    def calcular_presion_max_segura_pa(frecuencia_hz: float, mi_max: float = 0.5) -> float:
        return mi_max * math.sqrt(frecuencia_hz / 1e6) * 1e6


@dataclass(frozen=True)
class ClinicalStep:
    paso: int
    tiempo_s: float
    beta_medida_norm: float
    presion_focal_pa: float
    trp_pulso: float
    trp_acumulado: float
    shear_kpa: float
    expansion_rel: float
    mi: float
    ti: float
    delta_t_k: float
    estado: str


@dataclass(frozen=True)
class ClinicalSessionReport:
    twin_3d: DigitalTwin3DResult
    frecuencia_hz: float
    z_foco_objetivo_m: float
    presion_techo_mi_pa: float
    beta_inicial: float
    beta_objetivo: float
    beta_final: float
    trp_acumulado_total: float
    max_mi: float
    max_ti: float
    max_delta_t_k: float
    pasos_totales: int
    pulsos_activos: int
    objetivo_alcanzado: bool
    historial: List[ClinicalStep]


def simular_sesion_clinica_completa(
    frecuencia_hz: float = 2.2e5,
    z_foco_m: float = 0.050,
    beta_inicial: float = 1.00,
    beta_objetivo: float = 0.55,
    pasos_max: int = 25,
    ruido_opm_std: float = 0.015,
    semilla: int = 42,
) -> ClinicalSessionReport:
    """
    Ejecuta una sesion clinica simulada completa:
      Paso 1: Planificacion 3D con Gemelo Digital + NSGA-III.
      Paso 2: Lazo cerrado OPM-MEG + MPC con evaluacion Rayleigh-Plesset capilar.
    """
    # 1. Planificacion previa (Gemelo Digital 3D + NSGA-III)
    twin_res = optimizar_nsga3_gemelo_3d(
        frecuencia_hz=frecuencia_hz,
        z_foco_m=z_foco_m,
        seed=semilla,
    )

    # Techo estricto de presion focal para garantizar MI <= 0.5 (a 220 kHz -> ~0.2345 MPa)
    p_techo_mi = calcular_presion_max_segura_pa(frecuencia_hz, mi_max=0.5)
    p_techo_pa = min(3.5e5, p_techo_mi)
    p_piso_pa = min(1.2e5, p_techo_pa)

    # Candidatos de presion focal para el horizonte MPC
    candidatos = [
        0.0,
        round(0.55 * p_techo_pa, 1),
        round(0.75 * p_techo_pa, 1),
        round(0.90 * p_techo_pa, 1),
        round(p_techo_pa * 0.98, 1),
    ]

    # Pre-calculo de la respuesta capilar Rayleigh-Plesset para cada nivel candidato
    cache_burbuja: dict[float, CoupledBubbleResult] = {}
    for p_c in candidatos:
        if p_c > 0.0:
            cache_burbuja[p_c] = simular_burbuja_acoplada(
                frecuencia_hz=frecuencia_hz,
                presion_acustica_pa=p_c,
                confinado_capilar=True,
                ciclos=3,
                pasos_por_ciclo=400,
            )

    rng = random.Random(semilla)
    beta_estado = beta_inicial
    delta_t_k = 0.0
    integral_err = 0.0
    err_prev = 0.0
    p_prev = 0.0
    trp_acumulado = 0.0
    horizonte = 3

    historial: List[ClinicalStep] = []

    for k in range(1, pasos_max + 1):
        ruido = rng.gauss(0.0, ruido_opm_std) if ruido_opm_std > 0 else 0.0
        beta_med = max(0.05, beta_estado + ruido)
        ti_actual = delta_t_k / 1.65

        if beta_med <= beta_objetivo + 0.015:
            p_cmd = 0.0
            estado = "OBJETIVO_ALCANZADO_PAUSA"
        elif ti_actual >= 0.28 or delta_t_k >= 0.45:
            p_cmd = 0.0
            estado = "PROTECCION_TERMICA"
        else:
            err = beta_med - beta_objetivo
            integral_err += err
            deriv_err = err - err_prev
            err_prev = err
            p_pid_ref = min(
                p_techo_pa,
                max(p_piso_pa, 0.45e6 * err + 0.07e6 * integral_err + 0.02e6 * deriv_err),
            )

            mejor_j = float("inf")
            mejor_p = p_piso_pa
            for p_c in candidatos:
                if p_c > p_techo_pa:
                    continue
                b_sim = beta_med
                dt_sim = delta_t_k
                costo = 0.0
                trp_c = cache_burbuja[p_c].trp_liberacion if p_c > 0.0 else 0.0
                for _ in range(horizonte):
                    # La inhibicion neuronal escala con la fraccion de D2-Gly liberada en la diana
                    efecto_inh = 0.11 * trp_c * twin_res.trp_blanco_opt
                    b_sim = max(0.25, b_sim * (1.0 - efecto_inh) + 0.010 * (beta_inicial - b_sim))
                    calor = 0.022 * ((p_c / 2.3e5) ** 2)
                    dt_sim = max(0.0, dt_sim * 0.92 + calor)
                    ti_sim = dt_sim / 1.65

                    costo += (b_sim - beta_objetivo) ** 2
                    costo += 0.06 * ((p_c - p_pid_ref) / 2.5e5) ** 2
                    costo += 0.02 * ((p_c - p_prev) / 2.5e5) ** 2
                    if ti_sim > 0.30 or dt_sim >= 0.50:
                        costo += 100.0
                if costo < mejor_j:
                    mejor_j = costo
                    mejor_p = p_c

            p_cmd = mejor_p
            estado = "ACTIVO_MPC_SEGURO"

        if p_cmd > 0.0:
            res_b = cache_burbuja[p_cmd]
            trp_p = res_b.trp_liberacion
            shear_kpa = res_b.shear_max_pa / 1e3
            exp_rel = res_b.expansion_relativa
            mi_val = res_b.indice_mecanico
            calor_real = 0.022 * ((p_cmd / 2.3e5) ** 2)
            efecto_real = 0.11 * trp_p * twin_res.trp_blanco_opt
            beta_estado = max(0.25, beta_estado * (1.0 - efecto_real) + 0.010 * (beta_inicial - beta_estado))
            trp_acumulado = 1.0 - (1.0 - trp_acumulado) * (1.0 - 0.22 * trp_p)
        else:
            trp_p = 0.0
            shear_kpa = 0.0
            exp_rel = 1.0
            mi_val = 0.0
            calor_real = 0.0

        delta_t_k = max(0.0, delta_t_k * 0.92 + calor_real)
        ti_val = delta_t_k / 1.65
        p_prev = p_cmd

        historial.append(
            ClinicalStep(
                paso=k,
                tiempo_s=float(k),
                beta_medida_norm=beta_med,
                presion_focal_pa=p_cmd,
                trp_pulso=trp_p,
                trp_acumulado=trp_acumulado,
                shear_kpa=shear_kpa,
                expansion_rel=exp_rel,
                mi=mi_val,
                ti=ti_val,
                delta_t_k=delta_t_k,
                estado=estado,
            )
        )

    return ClinicalSessionReport(
        twin_3d=twin_res,
        frecuencia_hz=frecuencia_hz,
        z_foco_objetivo_m=z_foco_m,
        presion_techo_mi_pa=p_techo_pa,
        beta_inicial=beta_inicial,
        beta_objetivo=beta_objetivo,
        beta_final=historial[-1].beta_medida_norm,
        trp_acumulado_total=trp_acumulado,
        max_mi=max(h.mi for h in historial),
        max_ti=max(h.ti for h in historial),
        max_delta_t_k=max(h.delta_t_k for h in historial),
        pasos_totales=len(historial),
        pulsos_activos=sum(1 for h in historial if h.presion_focal_pa > 0.0),
        objetivo_alcanzado=historial[-1].beta_medida_norm <= beta_objetivo + 0.03,
        historial=historial,
    )


if __name__ == "__main__":
    rep = simular_sesion_clinica_completa()
    print("=== SIMULACION DE SESION CLINICA COMPLETA (NEUROGLYQ) ===")
    print(f"1) Gemelo 3D + NSGA-III -> Foco: {rep.twin_3d.foco_optimizado_m*1e3:.1f} mm (obj {rep.z_foco_objetivo_m*1e3:.1f} mm) | TRP_blanco={rep.twin_3d.trp_blanco_opt:.3f}")
    print(f"2) Techo seguro MI<=0.5 a {rep.frecuencia_hz/1e3:.0f} kHz: {rep.presion_techo_mi_pa/1e6:.3f} MPa")
    print(f"3) Lazo cerrado OPM-MEG + MPC -> Banda Beta: {rep.beta_inicial:.2f} -> {rep.beta_final:.3f} (obj {rep.beta_objetivo:.2f})")
    print(f"   Pulsos activos: {rep.pulsos_activos}/{rep.pasos_totales} s | Liberacion acumulada: {rep.trp_acumulado_total*100:.1f}%")
    print(f"   Seguridad ISO 60601-2-62 -> Max MI={rep.max_mi:.3f} | Max TI={rep.max_ti:.3f} | Max dT={rep.max_delta_t_k:.3f} K")
    print(f"   Objetivo alcanzado: {rep.objetivo_alcanzado}")
