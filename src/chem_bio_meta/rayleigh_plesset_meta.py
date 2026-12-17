#!/usr/bin/env python3
"""
Bloque A y B / CHEMBIO-03 + QMETA-02:
Simulador de dinamica de cavitacion estable (ecuacion de Rayleigh-Plesset
con termino viscoelastico de cubierta lipidica DSPC/DSPE-PEG2000) y validacion
de limites de seguridad acustica para NeuroGlyQ.

Todas las magnitudes operan en unidades SI canonicas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from src.quantum_core.zpe_kie_model import cargar_parametros_csv


@dataclass(frozen=True)
class BubbleSimulationResult:
    radio_equilibrio_m: float
    radio_min_m: float
    radio_max_m: float
    expansion_relativa: float
    frecuencia_hz: float
    presion_acustica_pa: float
    indice_mecanico_estimado: float
    seguro_cavitacion_estable: bool


def estimar_indice_mecanico(presion_pico_negativa_pa: float, frecuencia_hz: float) -> float:
    """
    Calcula el Indice Mecanico estandar: MI = P_-(MPa) / sqrt(f(MHz)).
    Devuelve una magnitud adimensional.
    """
    if presion_pico_negativa_pa < 0 or frecuencia_hz <= 0:
        raise ValueError("Presion debe ser >= 0 Pa y frecuencia > 0 Hz.")
    p_mpa = presion_pico_negativa_pa / 1e6
    f_mhz = frecuencia_hz / 1e6
    return p_mpa / math.sqrt(f_mhz)


def simular_rayleigh_plesset(
    r0_m: float,
    frecuencia_hz: float,
    presion_acustica_pa: float,
    rho_kg_m3: float = 1000.0,
    sigma_n_m: float = 0.055,
    mu_pa_s: float = 0.0035,
    gamma: float = 1.07,
    p0_pa: float = 101325.0,
    chi_n_m: float = 0.55,
    kappa_s_kg_s: float = 1.5e-8,
    ciclos: int = 3,
    pasos_por_ciclo: int = 1000,
) -> BubbleSimulationResult:
    """
    Integra numericamente (RK4 con paso adaptativo) la ecuacion de
    Rayleigh-Plesset modificada con cubierta fosfolipidica en unidades SI:
      rho * (R * R_dd + 1.5 * R_d^2) =
        (P0 + 2*sigma/R0)*(R0/R)^(3*gamma)
        - 2*sigma/R - 2*chi*(R/R0 - 1)/R
        - (4*mu/R + 4*kappa_s/R^2)*R_d
        - (P0 + P_ac(t))
    donde P_ac(t) = -P_a * sin(2 * pi * f * t).
    """
    if r0_m <= 0 or frecuencia_hz <= 0:
        raise ValueError("r0_m y frecuencia_hz deben ser positivos.")

    t_final = ciclos / frecuencia_hz
    dt_max = 1.0 / (frecuencia_hz * pasos_por_ciclo)
    dt_min = 1e-12

    r = r0_m
    v = 0.0
    t = 0.0

    radios: List[float] = [r]
    p_gas_eq = p0_pa + (2.0 * sigma_n_m / r0_m)

    def accel(r_curr: float, v_curr: float, t_curr: float) -> float:
        r_safe = max(r_curr, 0.2 * r0_m)
        p_ac = -presion_acustica_pa * math.sin(2.0 * math.pi * frecuencia_hz * t_curr)
        p_in = p_gas_eq * ((r0_m / r_safe) ** (3.0 * gamma))
        p_surf = (2.0 * sigma_n_m / r_safe) + (2.0 * chi_n_m * (r_safe / r0_m - 1.0) / r_safe)
        p_visc = ((4.0 * mu_pa_s / r_safe) + (4.0 * kappa_s_kg_s / (r_safe ** 2))) * v_curr
        p_ext = p0_pa + p_ac
        rhs = (p_in - p_surf - p_visc - p_ext) / rho_kg_m3
        return (rhs - 1.5 * (v_curr ** 2)) / r_safe

    while t < t_final:
        a_curr = abs(accel(r, v, t))
        dt_vel = 0.005 * max(r, 0.2 * r0_m) / max(abs(v), 1e-3)
        dt_acc = 0.02 * math.sqrt(max(r, 0.2 * r0_m) / max(a_curr, 1.0))
        dt = max(dt_min, min(dt_max, dt_vel, dt_acc, t_final - t))

        k1_r = v
        k1_v = accel(r, v, t)

        k2_r = v + 0.5 * dt * k1_v
        k2_v = accel(r + 0.5 * dt * k1_r, k2_r, t + 0.5 * dt)

        k3_r = v + 0.5 * dt * k2_v
        k3_v = accel(r + 0.5 * dt * k2_r, k3_r, t + 0.5 * dt)

        k4_r = v + dt * k3_v
        k4_v = accel(r + dt * k3_r, k4_r, t + dt)

        r = max(0.2 * r0_m, r + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r))
        v = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t += dt
        radios.append(r)

    r_min = min(radios)
    r_max = max(radios)
    mi = estimar_indice_mecanico(presion_acustica_pa, frecuencia_hz)
    seguro = (r_max / r0_m) < 2.0

    return BubbleSimulationResult(
        radio_equilibrio_m=r0_m,
        radio_min_m=r_min,
        radio_max_m=r_max,
        expansion_relativa=r_max / r0_m,
        frecuencia_hz=frecuencia_hz,
        presion_acustica_pa=presion_acustica_pa,
        indice_mecanico_estimado=mi,
        seguro_cavitacion_estable=seguro,
    )


def ejecutar_desde_csv(
    csv_path: Path = Path("data/parametros_simbolicos.csv"),
) -> Tuple[BubbleSimulationResult, BubbleSimulationResult]:
    """Ejecuta la simulacion para regimen cortical (650 kHz) y profundo (220 kHz)."""
    params = cargar_parametros_csv(csv_path)
    r0 = float(params["radio_equilibrio_mb"]["valor_o_rango_simbolico"])
    f_cort = float(params["frecuencia_cortical"]["valor_o_rango_simbolico"])
    f_deep = float(params["frecuencia_profunda"]["valor_o_rango_simbolico"])
    p_ac = 3.0e5  # 0.3 MPa nominal del protocolo

    res_cort = simular_rayleigh_plesset(r0_m=r0, frecuencia_hz=f_cort, presion_acustica_pa=p_ac)
    res_deep = simular_rayleigh_plesset(r0_m=r0, frecuencia_hz=f_deep, presion_acustica_pa=p_ac)
    return res_cort, res_deep


if __name__ == "__main__":
    cort, deep = ejecutar_desde_csv()
    print(
        f"Cortical (650 kHz): R_max/R0={cort.expansion_relativa:.3f}, "
        f"MI={cort.indice_mecanico_estimado:.3f}, estable={cort.seguro_cavitacion_estable}"
    )
    print(
        f"Profundo (220 kHz): R_max/R0={deep.expansion_relativa:.3f}, "
        f"MI={deep.indice_mecanico_estimado:.3f}, estable={deep.seguro_cavitacion_estable}"
    )
