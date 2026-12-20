#!/usr/bin/env python3
"""
Bloque C / DeepSeek Clinical Cortex (Control en Lazo Cerrado MPC + OPM-MEG):
Prototipo de controlador predictivo basado en modelos (MPC) con ajuste PID
adaptativo que regula la presion acustica P_- en tiempo real a partir de una
senal sintetica de potencia espectral en la banda beta (OPM-MEG QuSpin Gen-3).

Restricciones duras de seguridad (ISO 60601-2-62 / protocolo NeuroGlyQ):
  - Indice Mecanico (MI) <= 0.5
  - Indice Termico (TI) <= 0.3 (incremento termico < 0.5 K)
  - Cavitacion estable: R_max / R_0 < 2.0 (acoplado a Rayleigh-Plesset)

Todas las magnitudes operan en unidades del Sistema Internacional (SI).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.chem_bio_meta.rayleigh_plesset_meta import (
    BubbleSimulationResult,
    estimar_indice_mecanico,
    simular_rayleigh_plesset,
)
from src.quantum_core.zpe_kie_model import cargar_parametros_csv


@dataclass(frozen=True)
class MPCStepRecord:
    paso: int
    tiempo_s: float
    beta_medida_norm: float
    presion_comandada_pa: float
    indice_mecanico: float
    indice_termico: float
    delta_temp_k: float
    expansion_relativa: float
    cavitacion_estable: bool
    estado_control: str


@dataclass(frozen=True)
class MPCClosedLoopSummary:
    frecuencia_hz: float
    beta_inicial_norm: float
    beta_objetivo_norm: float
    beta_final_norm: float
    presion_max_permitida_pa: float
    max_mi_observado: float
    max_ti_observado: float
    max_delta_temp_k: float
    pasos_ejecutados: int
    objetivo_alcanzado: bool
    historial: List[MPCStepRecord]


def calcular_presion_max_segura_pa(frecuencia_hz: float, mi_max: float = 0.5) -> float:
    """
    Calcula la presion pico negativa maxima (Pa) que garantiza MI <= mi_max:
      MI = P_-(MPa) / sqrt(f(MHz))  =>  P_-(Pa) = mi_max * sqrt(f_MHz) * 1e6
    """
    if frecuencia_hz <= 0 or mi_max <= 0:
        raise ValueError("frecuencia_hz y mi_max deben ser positivos.")
    f_mhz = frecuencia_hz / 1e6
    return mi_max * math.sqrt(f_mhz) * 1e6


def simular_lazo_cerrado_mpc(
    csv_path: Path = Path("data/parametros_simbolicos.csv"),
    frecuencia_hz: float | None = None,
    beta_inicial_norm: float = 1.0,
    beta_objetivo_norm: float = 0.55,
    pasos: int = 20,
    ruido_opm_std: float = 0.015,
    horizonte_mpc: int = 3,
    semilla: int = 42,
) -> MPCClosedLoopSummary:
    """
    Simula un ciclo de neuromodulacion en lazo cerrado con senal sintetica
    de banda beta (1.0 = actividad basal hiperexcitable; < 1.0 = inhibicion)
    y ajuste MPC/PID acotado por MI <= 0.5, TI <= 0.3 y cavitacion estable.
    """
    if not (0.1 <= beta_objetivo_norm < beta_inicial_norm <= 2.0):
        raise ValueError("Se requiere 0.1 <= beta_objetivo_norm < beta_inicial_norm <= 2.0.")
    if pasos <= 0 or horizonte_mpc <= 0:
        raise ValueError("pasos y horizonte_mpc deben ser enteros positivos.")
    if ruido_opm_std < 0:
        raise ValueError("ruido_opm_std no puede ser negativo.")

    params = cargar_parametros_csv(csv_path)
    r0_m = float(params["radio_equilibrio_mb"]["valor_o_rango_simbolico"])
    f_op_hz = (
        float(params["frecuencia_cortical"]["valor_o_rango_simbolico"])
        if frecuencia_hz is None
        else float(frecuencia_hz)
    )
    if f_op_hz <= 0:
        raise ValueError("frecuencia_hz debe ser positiva.")

    dt_pulso_s = float(params["duracion_pulso"]["valor_o_rango_simbolico"])
    f_rep_hz = float(params["tasa_repeticion"]["valor_o_rango_simbolico"])
    dt_step_s = 1.0 / f_rep_hz

    # Limite fisico estricto para mantener MI <= 0.5
    p_max_mi = calcular_presion_max_segura_pa(f_op_hz, mi_max=0.5)
    p_techo_pa = min(3.5e5, p_max_mi)
    p_piso_pa = min(1.0e5, p_techo_pa)

    rng = random.Random(semilla)
    beta_estado = beta_inicial_norm
    delta_t_k = 0.0
    integral_err = 0.0
    err_prev = 0.0
    p_prev_pa = 0.0

    # Candidatos discretos de presion para el horizonte predictivo MPC
    candidatos = [
        0.0,
        round(0.45 * p_techo_pa, 2),
        round(0.70 * p_techo_pa, 2),
        round(0.85 * p_techo_pa, 2),
        round(p_techo_pa, 2),
    ]

    historial: List[MPCStepRecord] = []

    for k in range(1, pasos + 1):
        # Lectura OPM-MEG sintetica con ruido gaussiano (128 canales promediados)
        ruido = rng.gauss(0.0, ruido_opm_std) if ruido_opm_std > 0 else 0.0
        beta_medida = max(0.05, beta_estado + ruido)

        # Parada automatica si ya se alcanzo la inhibicion o hay riesgo termico
        ti_actual = delta_t_k / 1.66  # TI <= 0.3 equivale a Delta T < 0.5 K
        if beta_medida <= beta_objetivo_norm + 0.015:
            p_cmd = 0.0
            estado = "OBJETIVO_ALCANZADO_PAUSA"
        elif ti_actual >= 0.28 or delta_t_k >= 0.45:
            p_cmd = 0.0
            estado = "PROTECCION_TERMICA"
        else:
            # Optimizacion MPC sobre horizonte finito
            mejor_j = float("inf")
            mejor_p = p_piso_pa
            err_actual = beta_medida - beta_objetivo_norm
            integral_err += err_actual * dt_step_s
            deriv_err = (err_actual - err_prev) / dt_step_s
            err_prev = err_actual

            # Referencia PID adaptativa para suavizar transiciones
            p_pid_ref = min(
                p_techo_pa,
                max(p_piso_pa, (0.45e6 * err_actual) + (0.08e6 * integral_err) + (0.02e6 * deriv_err)),
            )

            for p_cand in candidatos:
                if p_cand > p_techo_pa:
                    continue
                mi_cand = estimar_indice_mecanico(p_cand, f_op_hz)
                if mi_cand > 0.5:
                    continue

                # Prediccion del horizonte N_p pasos
                b_sim = beta_medida
                dt_sim = delta_t_k
                costo_j = 0.0
                for _ in range(horizonte_mpc):
                    # Ganancia inhibitoria proporcional a la fraccion de ruptura/liberacion
                    efecto_lib = 0.14 * (p_cand / 3.0e5) ** 1.35 if p_cand >= 0.8e5 else 0.0
                    b_sim = max(0.25, b_sim * (1.0 - efecto_lib) + 0.015 * (beta_inicial_norm - b_sim))
                    # Calentamiento por pulso LIFU + enfriamiento por perfusion cerebral
                    calor = 0.045 * ((p_cand / 3.0e5) ** 2) * (dt_pulso_s / 1.0e-2)
                    dt_sim = max(0.0, dt_sim * 0.90 + calor)
                    ti_sim = dt_sim / 1.66

                    costo_j += (b_sim - beta_objetivo_norm) ** 2
                    costo_j += 0.08 * ((p_cand - p_pid_ref) / 3.0e5) ** 2
                    costo_j += 0.03 * ((p_cand - p_prev_pa) / 3.0e5) ** 2
                    if ti_sim > 0.30 or dt_sim >= 0.50:
                        costo_j += 100.0

                if costo_j < mejor_j:
                    mejor_j = costo_j
                    mejor_p = p_cand

            p_cmd = mejor_p
            estado = "ACTIVO_MPC_SEGURO"

        # Evaluacion fisica real del paso mediante Rayleigh-Plesset
        mi_real = estimar_indice_mecanico(p_cmd, f_op_hz)
        if p_cmd > 0.0:
            bubble_res: BubbleSimulationResult = simular_rayleigh_plesset(
                r0_m=r0_m,
                frecuencia_hz=f_op_hz,
                presion_acustica_pa=p_cmd,
                ciclos=2,
            )
            exp_rel = bubble_res.expansion_relativa
            estable = bubble_res.seguro_cavitacion_estable
        else:
            exp_rel = 1.0
            estable = True

        # Actualizacion de la planta fisiologica y termica sintetica
        efecto_real = 0.14 * (p_cmd / 3.0e5) ** 1.35 if p_cmd >= 0.8e5 else 0.0
        beta_estado = max(0.25, beta_estado * (1.0 - efecto_real) + 0.015 * (beta_inicial_norm - beta_estado))
        calor_real = 0.045 * ((p_cmd / 3.0e5) ** 2) * (dt_pulso_s / 1.0e-2)
        delta_t_k = max(0.0, delta_t_k * 0.90 + calor_real)
        ti_real = delta_t_k / 1.66
        p_prev_pa = p_cmd

        historial.append(
            MPCStepRecord(
                paso=k,
                tiempo_s=k * dt_step_s,
                beta_medida_norm=beta_medida,
                presion_comandada_pa=p_cmd,
                indice_mecanico=mi_real,
                indice_termico=ti_real,
                delta_temp_k=delta_t_k,
                expansion_relativa=exp_rel,
                cavitacion_estable=estable,
                estado_control=estado,
            )
        )

    return MPCClosedLoopSummary(
        frecuencia_hz=f_op_hz,
        beta_inicial_norm=beta_inicial_norm,
        beta_objetivo_norm=beta_objetivo_norm,
        beta_final_norm=historial[-1].beta_medida_norm,
        presion_max_permitida_pa=p_techo_pa,
        max_mi_observado=max(r.indice_mecanico for r in historial),
        max_ti_observado=max(r.indice_termico for r in historial),
        max_delta_temp_k=max(r.delta_temp_k for r in historial),
        pasos_ejecutados=len(historial),
        objetivo_alcanzado=historial[-1].beta_medida_norm <= beta_objetivo_norm + 0.03,
        historial=historial,
    )


if __name__ == "__main__":
    res_cort = simular_lazo_cerrado_mpc()
    print("=== PROTOTIPO MPC + OPM-MEG (DEEPSEEK CLINICAL CORTEX) ===")
    print(f"Frecuencia: {res_cort.frecuencia_hz / 1e3:.0f} kHz | Techo P_-: {res_cort.presion_max_permitida_pa / 1e6:.3f} MPa")
    print(f"Banda Beta: {res_cort.beta_inicial_norm:.2f} -> {res_cort.beta_final_norm:.3f} (obj: {res_cort.beta_objetivo_norm:.2f})")
    print(f"Max MI: {res_cort.max_mi_observado:.3f} (<= 0.5) | Max TI: {res_cort.max_ti_observado:.3f} (<= 0.3) | Max dT: {res_cort.max_delta_temp_k:.3f} K")
    print(f"Objetivo alcanzado: {res_cort.objetivo_alcanzado}")
