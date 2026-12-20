#!/usr/bin/env python3
"""
Bloque A y B / Extension Avanzada de Rayleigh-Plesset:
Simulador viscoelastico con:
  1) Confinamiento capilar cerebral (vaso de diametro 8 um vs. fluido libre)
  2) Esfuerzo cortante microfluidico (tau_shear = 4 * mu * |dR/dt| / R)
  3) Cinetica de ruptura del enlace tioester calibrado (TRP / liberacion D2-Gly)
  4) Acoplamiento termico ISO 60601-2-62 (Indice Termico TI y Delta_T)

Todas las magnitudes operan en unidades SI canonicas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CoupledBubbleResult:
    frecuencia_hz: float
    presion_acustica_pa: float
    confinado_capilar: bool
    expansion_relativa: float
    shear_max_pa: float
    trp_liberacion: float
    indice_mecanico: float
    indice_termico: float
    delta_t_k: float
    seguro_protocolo: bool


def simular_burbuja_acoplada(
    frecuencia_hz: float,
    presion_acustica_pa: float,
    r0_m: float = 1.5e-6,
    confinado_capilar: bool = True,
    diametro_capilar_m: float = 8.0e-6,
    rho_kg_m3: float = 1000.0,
    sigma_n_m: float = 0.055,
    mu_pa_s: float = 0.0035,
    gamma: float = 1.07,
    p0_pa: float = 101325.0,
    chi_n_m: float = 0.55,
    kappa_s_kg_s: float = 1.5e-8,
    ciclos: int = 4,
    pasos_por_ciclo: int = 600,
) -> CoupledBubbleResult:
    """
    Integra Rayleigh-Plesset modificada con cubierta fosfolipidica y
    confinamiento capilar efectivo, calculando esfuerzo cortante maximo,
    fraccion de liberacion de D2-Gly (TRP) y calentamiento tisular (TI / dT).
    """
    if r0_m <= 0 or frecuencia_hz <= 0 or presion_acustica_pa < 0:
        raise ValueError("Parametros fisicos fuera de rango valido.")

    # Factor de confinamiento capilar (aumenta rigidez efectiva y amortiguamiento viscoso)
    if confinado_capilar:
        ratio_cap = (2.0 * r0_m) / max(diametro_capilar_m, 2.5 * r0_m)
        k_wall = 1.0 + 0.35 * (ratio_cap ** 2)
        mu_eff = mu_pa_s * (1.0 + 0.45 * ratio_cap)
    else:
        k_wall = 1.0
        mu_eff = mu_pa_s

    t_final = ciclos / frecuencia_hz
    dt_max = 1.0 / (frecuencia_hz * pasos_por_ciclo)
    dt_min = 1e-12

    r = r0_m
    v = 0.0
    t = 0.0

    r_max = r
    shear_max = 0.0
    dosis_cizalla = 0.0
    p_gas_eq = p0_pa + (2.0 * sigma_n_m / r0_m)

    def accel(r_curr: float, v_curr: float, t_curr: float) -> float:
        r_safe = max(r_curr, 0.2 * r0_m)
        p_ac = -presion_acustica_pa * math.sin(2.0 * math.pi * frecuencia_hz * t_curr)
        p_in = p_gas_eq * ((r0_m / r_safe) ** (3.0 * gamma))
        p_surf = (2.0 * sigma_n_m / r_safe) + (
            2.0 * chi_n_m * k_wall * (r_safe / r0_m - 1.0) / r_safe
        )
        p_visc = ((4.0 * mu_eff / r_safe) + (4.0 * kappa_s_kg_s / (r_safe ** 2))) * v_curr
        p_ext = p0_pa + p_ac
        rhs = (p_in - p_surf - p_visc - p_ext) / rho_kg_m3
        return (rhs - 1.5 * (v_curr ** 2)) / r_safe

    while t < t_final:
        a_curr = abs(accel(r, v, t))
        dt_vel = 0.008 * max(r, 0.2 * r0_m) / max(abs(v), 1e-3)
        dt_acc = 0.025 * math.sqrt(max(r, 0.2 * r0_m) / max(a_curr, 1.0))
        dt = max(dt_min, min(dt_max, dt_vel, dt_acc, t_final - t))

        k1_r, k1_v = v, accel(r, v, t)
        k2_r = v + 0.5 * dt * k1_v
        k2_v = accel(r + 0.5 * dt * k1_r, k2_r, t + 0.5 * dt)
        k3_r = v + 0.5 * dt * k2_v
        k3_v = accel(r + 0.5 * dt * k2_r, k3_r, t + 0.5 * dt)
        k4_r = v + dt * k3_v
        k4_v = accel(r + dt * k3_r, k4_r, t + dt)

        r = max(0.2 * r0_m, r + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r))
        v = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        t += dt

        r_max = max(r_max, r)
        # Esfuerzo cortante microfluidico instantaneo en la pared lipida (Pa)
        shear_inst = 4.0 * mu_eff * abs(v) / max(r, 0.2 * r0_m)
        shear_max = max(shear_max, shear_inst)
        # Acumulacion de cizalla por encima del umbral mecanico (1.2 kPa) durante el pulso
        if shear_inst > 1200.0:
            dosis_cizalla += (shear_inst - 1200.0) * dt

    # Modelo de ruptura del enlace tioester calibrado (TRP en [0, 1]) para pulso de 10 ms
    # Escala la cizalla acumulada de 'ciclos' a un pulso completo de 10 ms
    escala_pulso = (0.010 * frecuencia_hz) / ciclos
    dosis_10ms = dosis_cizalla * escala_pulso
    trp = 1.0 - math.exp(-dosis_10ms / 22.0)

    mi = (presion_acustica_pa / 1e6) / math.sqrt(frecuencia_hz / 1e6)
    # Indice termico TI para pulso de 10 ms a 1 Hz (duty = 1%) en tejido cerebral
    duty = 0.01
    i_spta_w_cm2 = ((presion_acustica_pa ** 2) / (2.0 * 1540.0 * rho_kg_m3) * duty) / 1e4
    ti = min(2.0, i_spta_w_cm2 * 1.15 * (frecuencia_hz / 1e6) * 10.0)
    delta_t_k = ti * 1.65

    exp_rel = r_max / r0_m
    seguro = (exp_rel < 2.0) and (mi <= 0.5) and (ti <= 0.3) and (delta_t_k < 0.5)

    return CoupledBubbleResult(
        frecuencia_hz=frecuencia_hz,
        presion_acustica_pa=presion_acustica_pa,
        confinado_capilar=confinado_capilar,
        expansion_relativa=exp_rel,
        shear_max_pa=shear_max,
        trp_liberacion=trp,
        indice_mecanico=mi,
        indice_termico=ti,
        delta_t_k=delta_t_k,
        seguro_protocolo=seguro,
    )


def barrido_comparativo() -> List[CoupledBubbleResult]:
    presiones = [1.5e5, 2.0e5, 2.3e5, 2.5e5, 3.0e5, 3.5e5]
    resultados: List[CoupledBubbleResult] = []
    for freq in (2.2e5, 6.5e5):
        for p in presiones:
            resultados.append(simular_burbuja_acoplada(freq, p, confinado_capilar=True))
    return resultados


if __name__ == "__main__":
    print("=== RAYLEIGH-PLESSET ACOPLADO (CAPILAR 8 um + CIZALLA + TRP + TERMICO) ===")
    for res in barrido_comparativo():
        print(
            f"f={res.frecuencia_hz/1e3:3.0f} kHz | P={res.presion_acustica_pa/1e6:.2f} MPa | "
            f"Rmax/R0={res.expansion_relativa:.3f} | Shear={res.shear_max_pa/1e3:5.2f} kPa | "
            f"TRP={res.trp_liberacion*100:5.1f}% | MI={res.indice_mecanico:.3f} | "
            f"TI={res.indice_termico:.4f} | dT={res.delta_t_k:.4f} K | Seguro={res.seguro_protocolo}"
        )
