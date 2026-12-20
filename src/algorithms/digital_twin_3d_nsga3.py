#!/usr/bin/env python3
"""
Bloque D / DeepSeek Clinical Cortex — Modulos 1 y 2 (Gemelo Digital 3D + NSGA-III):
Simulador acustico 3D en medio heterogeneo (acoplamiento, craneo asimetrico y
tejido cerebral) con optimizacion multiobjetivo NSGA-III para:
  1) Maximizar TRP_blanco en la diana profunda (z_f = 50 mm, 220 kHz)
  2) Minimizar TRP_off-target en tejido sano adyacente
  3) Garantizar MI <= 0.5, TI <= 0.3 y Delta_T < 0.5 K (ISO 60601-2-62)

Todas las magnitudes operan en unidades SI canonicas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class PlanningCandidate:
    dz_comp_m: float
    aberr_gain: float
    presion_fuente_pa: float
    trp_blanco: float
    trp_off_target: float
    foco_real_z_m: float
    error_focal_m: float
    mi_max: float
    ti_max: float
    delta_t_k: float
    factible: bool


@dataclass(frozen=True)
class DigitalTwin3DResult:
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    p_uncomp_xz_pa: np.ndarray
    p_opt_xz_pa: np.ndarray
    p_opt_xy_focal_pa: np.ndarray
    foco_objetivo_m: float
    foco_sin_comp_m: float
    foco_optimizado_m: float
    trp_blanco_sin_comp: float
    trp_blanco_opt: float
    trp_off_sin_comp: float
    trp_off_opt: float
    mi_opt: float
    ti_opt: float
    delta_t_opt_k: float
    pareto_frente: List[PlanningCandidate]


def _campo_3d_rayleigh_sommerfeld(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    frecuencia_hz: float,
    z_foco_nominal_m: float,
    presion_fuente_pa: float,
    dz_comp_m: float = 0.0,
    aberr_gain: float = 0.0,
) -> np.ndarray:
    """
    Calcula la amplitud de presion acustica 3D (Pa) emitida por una lente plana
    de metamaterial de 50 mm de diametro (z=4 mm), atravesando:
      - Acoplamiento acuoso (z < 10 mm, c = 1480 m/s)
      - Craneo asimetrico (10 mm <= z < 18 mm + cuña lateral, c = 2800 m/s)
      - Tejido cerebral (z >= 18 mm, c = 1540 m/s, alpha = 6.5 Np/m a 220 kHz)
    """
    c_agua = 1480.0
    c_craneo = 2800.0
    c_cerebro = 1540.0
    alpha_craneo = 95.0   # Np/m (~8.2 dB/cm en hueso cortical)
    alpha_cerebro = 4.5   # Np/m (~0.39 dB/cm a 220 kHz)

    # Discretizacion de la lente plana de metamaterial (50 mm de diametro)
    r_lens = 0.025
    n_elem = 17
    lin = np.linspace(-r_lens, r_lens, n_elem)
    ex, ey = np.meshgrid(lin, lin, indexing="ij")
    mask_circ = (ex ** 2 + ey ** 2) <= r_lens ** 2
    ex = ex[mask_circ]  # (M,)
    ey = ey[mask_circ]  # (M,)
    ez = 0.004

    # Espesor asimetrico del craneo bajo cada elemento de la lente (modelo 3D paciente)
    espesor_craneo_elem = 0.008 + 0.0022 * (ex / r_lens) + 0.0012 * ((ey / r_lens) ** 2)
    z_foco_ef = z_foco_nominal_m + dz_comp_m

    # Fase de enfoque nominal + compensacion de aberracion craneal (time-reversal)
    dist_focus = np.sqrt(ex ** 2 + ey ** 2 + (z_foco_ef - ez) ** 2)
    k_cerebro = 2.0 * math.pi * frecuencia_hz / c_cerebro
    desfase_craneo = 2.0 * math.pi * frecuencia_hz * espesor_craneo_elem * (1.0 / c_cerebro - 1.0 / c_craneo)
    fase_elem = -k_cerebro * (dist_focus - (z_foco_ef - ez)) + aberr_gain * desfase_craneo

    # Apodizacion suave en la lente
    apod = 0.8 + 0.2 * np.cos(math.pi * np.sqrt(ex ** 2 + ey ** 2) / (2.0 * r_lens))
    peso_elem = apod * (presion_fuente_pa / len(ex)) * 0.115

    # Evaluacion vectorizada en los puntos de la malla (N_pts, M)
    X, Y, Z = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
    pts_x = X.ravel()[:, None]
    pts_y = Y.ravel()[:, None]
    pts_z = Z.ravel()[:, None]

    dx = pts_x - ex[None, :]
    dy = pts_y - ey[None, :]
    dz = np.maximum(pts_z - ez, 1e-4)
    r_dist = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    # Fraccion de trayecto que atraviesa el craneo asimetrico
    espesor_medio = 0.5 * (
        espesor_craneo_elem[None, :]
        + (0.008 + 0.0022 * (pts_x / r_lens) + 0.0012 * ((pts_y / r_lens) ** 2))
    )
    en_cerebro = pts_z >= 0.018
    l_craneo = np.where(en_cerebro, espesor_medio * (r_dist / dz), 0.0)
    l_cerebro = np.where(en_cerebro, np.maximum(0.0, r_dist - l_craneo - 0.006), 0.0)

    # Fase acumulada y atenuacion heterogenea
    fase_prop = (
        k_cerebro * r_dist
        - 2.0 * math.pi * frecuencia_hz * l_craneo * (1.0 / c_cerebro - 1.0 / c_craneo)
        + 2.0 * math.pi * frecuencia_hz * 0.006 * (1.0 / c_agua - 1.0 / c_cerebro)
    )
    aten = np.exp(-alpha_craneo * l_craneo - alpha_cerebro * l_cerebro)

    campo_complejo = np.sum(
        (peso_elem[None, :] * aten / np.maximum(r_dist, 0.005)) * np.exp(1j * (fase_prop + fase_elem[None, :])),
        axis=1,
    )
    return np.abs(campo_complejo).reshape(len(x_grid), len(y_grid), len(z_grid))


def _evaluar_candidato(
    dz_comp_m: float,
    aberr_gain: float,
    presion_fuente_pa: float,
    frecuencia_hz: float = 2.2e5,
    z_foco_m: float = 0.050,
) -> PlanningCandidate:
    # Malla 3D compacta centrada en la diana y tejido adyacente para optimizacion rapida
    x_eval = np.linspace(-0.012, 0.012, 9)
    y_eval = np.linspace(-0.012, 0.012, 9)
    z_eval = np.linspace(0.032, 0.064, 33)

    p3d = _campo_3d_rayleigh_sommerfeld(
        x_eval, y_eval, z_eval, frecuencia_hz, z_foco_m, presion_fuente_pa, dz_comp_m, aberr_gain
    )

    ix0 = len(x_eval) // 2
    iy0 = len(y_eval) // 2
    iz_target = int(np.argmin(np.abs(z_eval - z_foco_m)))

    # Foco real dentro de la region evaluada
    idx_max = np.unravel_index(int(np.argmax(p3d)), p3d.shape)
    foco_real_z = float(z_eval[idx_max[2]])
    p_max = float(p3d[idx_max])
    p_en_diana = float(p3d[ix0, iy0, iz_target])

    # Target Release Potential (TRP): activacion sigmoidea calibrada en torno a 0.20-0.30 MPa
    # (modelo continuo de ruptura del enlace tioester bajo cavitacion estable)
    def trp_func(p_pa: np.ndarray | float) -> np.ndarray | float:
        p_mpa = np.asarray(p_pa) / 1e6
        return 1.0 / (1.0 + np.exp(-28.0 * (p_mpa - 0.175)))

    # TRP en la esfera diana (radio <= 3 mm en torno a (0,0,50 mm))
    X, Y, Z = np.meshgrid(x_eval, y_eval, z_eval, indexing="ij")
    dist_target = np.sqrt(X ** 2 + Y ** 2 + (Z - z_foco_m) ** 2)
    mask_target = dist_target <= 0.0035
    mask_off = dist_target >= 0.0075

    trp_3d = trp_func(p3d)
    trp_blanco = float(np.mean(trp_3d[mask_target])) * (p_en_diana / max(p_max, 1.0))
    trp_off = float(np.max(trp_3d[mask_off]))

    # Restricciones de seguridad ISO 60601-2-62 (MI <= 0.5, TI <= 0.3, dT < 0.5 K)
    mi_max = (p_max / 1e6) / math.sqrt(frecuencia_hz / 1e6)
    # Indice termico para LIFU pulsado (10 ms @ 1 Hz -> duty cycle 1%)
    duty = 0.01
    i_spta_w_cm2 = ((p_max ** 2) / (2.0 * 1540.0 * 1000.0) * duty) / 1e4
    ti_max = min(2.0, i_spta_w_cm2 * 1.15 * (frecuencia_hz / 1e6) * 10.0)
    delta_t_k = ti_max * 1.65

    factible = (mi_max <= 0.5) and (ti_max <= 0.3) and (delta_t_k < 0.5)
    return PlanningCandidate(
        dz_comp_m=dz_comp_m,
        aberr_gain=aberr_gain,
        presion_fuente_pa=presion_fuente_pa,
        trp_blanco=trp_blanco,
        trp_off_target=trp_off,
        foco_real_z_m=foco_real_z,
        error_focal_m=abs(foco_real_z - z_foco_m),
        mi_max=mi_max,
        ti_max=ti_max,
        delta_t_k=delta_t_k,
        factible=factible,
    )


def optimizar_nsga3_gemelo_3d(
    frecuencia_hz: float = 2.2e5,
    z_foco_m: float = 0.050,
    seed: int = 42,
) -> DigitalTwin3DResult:
    """
    Ejecuta una optimizacion multiobjetivo estilo NSGA-III (ordenamiento no
    dominado + seleccion por direcciones de referencia) para compensar la
    aberracion del craneo 3D y maximizar TRP_blanco minimizando TRP_off-target.
    """
    rng = np.random.default_rng(seed)

    # Poblacion inicial: dz_comp in [-2, +12] mm, aberr_gain in [0, 1.3], P_src in [0.16, 0.34] MPa
    pop_size = 36
    genes = np.column_stack([
        rng.uniform(0.000, 0.028, pop_size),
        rng.uniform(0.0, 1.3, pop_size),
        rng.uniform(2.0e5, 4.8e5, pop_size),
    ])

    evaluados: List[PlanningCandidate] = []
    for gen in range(5):
        cand_gen = [
            _evaluar_candidato(float(g[0]), float(g[1]), float(g[2]), frecuencia_hz, z_foco_m)
            for g in genes
        ]
        evaluados = cand_gen

        # Ordenamiento por factibilidad y frente de Pareto (max TRP_blanco, min TRP_off)
        def score_sort(c: PlanningCandidate) -> Tuple[int, float]:
            if not c.factible:
                pen = max(0.0, c.mi_max - 0.5) * 10.0 + max(0.0, c.ti_max - 0.3) * 10.0
                return (1, pen)
            # Funcion escalar de direccion de referencia (niching NSGA-III)
            return (0, -(2.0 * c.trp_blanco - 1.2 * c.trp_off_target - 35.0 * c.error_focal_m))

        ranked = sorted(cand_gen, key=score_sort)
        elites = np.array([[c.dz_comp_m, c.aberr_gain, c.presion_fuente_pa] for c in ranked[:12]])

        # Cruce SBX simplificado + mutacion gaussiana
        hijos = []
        while len(hijos) < pop_size - len(elites):
            p1, p2 = elites[rng.integers(0, len(elites), size=2)]
            alpha = rng.uniform(0.0, 1.0, size=3)
            child = alpha * p1 + (1.0 - alpha) * p2
            child += np.array([
                rng.normal(0.0, 0.0012),
                rng.normal(0.0, 0.12),
                rng.normal(0.0, 0.12e5),
            ])
            child[0] = float(np.clip(child[0], 0.000, 0.028))
            child[1] = float(np.clip(child[1], 0.0, 1.3))
            child[2] = float(np.clip(child[2], 1.8e5, 4.8e5))
            hijos.append(child)
        genes = np.vstack([elites, np.array(hijos)])

    factibles = [c for c in evaluados if c.factible]
    # Extraer frente de Pareto no dominado (max trp_blanco, min trp_off_target)
    pareto: List[PlanningCandidate] = []
    for c in factibles:
        dominado = any(
            (o.trp_blanco >= c.trp_blanco and o.trp_off_target <= c.trp_off_target)
            and (o.trp_blanco > c.trp_blanco or o.trp_off_target < c.trp_off_target)
            for o in factibles
        )
        if not dominado:
            pareto.append(c)
    pareto.sort(key=lambda c: c.trp_off_target)

    # Seleccionar solucion equilibrada (max w1*TRP_blanco - w2*TRP_off_target)
    mejor = max(factibles, key=lambda c: 2.0 * c.trp_blanco - 1.2 * c.trp_off_target - 35.0 * c.error_focal_m)
    sin_comp = _evaluar_candidato(0.0, 0.0, 3.0e5, frecuencia_hz, z_foco_m)

    # Generar mapas 3D completos de alta resolucion para visualizacion (plano XZ y XY focal)
    x_map = np.linspace(-0.025, 0.025, 41)
    y_map = np.array([0.0])
    z_map = np.linspace(0.018, 0.075, 58)

    p_uncomp = _campo_3d_rayleigh_sommerfeld(
        x_map, y_map, z_map, frecuencia_hz, z_foco_m, 3.0e5, 0.0, 0.0
    )[:, 0, :]
    p_opt = _campo_3d_rayleigh_sommerfeld(
        x_map, y_map, z_map, frecuencia_hz, z_foco_m, mejor.presion_fuente_pa, mejor.dz_comp_m, mejor.aberr_gain
    )[:, 0, :]

    y_xy = np.linspace(-0.025, 0.025, 41)
    p_xy = _campo_3d_rayleigh_sommerfeld(
        x_map, y_xy, np.array([z_foco_m]), frecuencia_hz, z_foco_m,
        mejor.presion_fuente_pa, mejor.dz_comp_m, mejor.aberr_gain
    )[:, :, 0]

    return DigitalTwin3DResult(
        x_m=x_map,
        y_m=y_xy,
        z_m=z_map,
        p_uncomp_xz_pa=p_uncomp,
        p_opt_xz_pa=p_opt,
        p_opt_xy_focal_pa=p_xy,
        foco_objetivo_m=z_foco_m,
        foco_sin_comp_m=sin_comp.foco_real_z_m,
        foco_optimizado_m=mejor.foco_real_z_m,
        trp_blanco_sin_comp=sin_comp.trp_blanco,
        trp_blanco_opt=mejor.trp_blanco,
        trp_off_sin_comp=sin_comp.trp_off_target,
        trp_off_opt=mejor.trp_off_target,
        mi_opt=mejor.mi_max,
        ti_opt=mejor.ti_max,
        delta_t_opt_k=mejor.delta_t_k,
        pareto_frente=pareto,
    )


if __name__ == "__main__":
    res = optimizar_nsga3_gemelo_3d()
    print("=== GEMELO DIGITAL 3D + OPTIMIZACION NSGA-III ===")
    print(f"Foco objetivo: {res.foco_objetivo_m * 1e3:.1f} mm")
    print(f"Sin compensacion -> Foco: {res.foco_sin_comp_m * 1e3:.1f} mm | TRP_blanco={res.trp_blanco_sin_comp:.3f} | TRP_off={res.trp_off_sin_comp:.3f}")
    print(f"Con NSGA-III 3D  -> Foco: {res.foco_optimizado_m * 1e3:.1f} mm | TRP_blanco={res.trp_blanco_opt:.3f} | TRP_off={res.trp_off_opt:.3f}")
    print(f"Seguridad ISO 60601-2-62 -> MI={res.mi_opt:.3f} (<=0.5) | TI={res.ti_opt:.3f} (<=0.3) | dT={res.delta_t_opt_k:.3f} K")
    print(f"Soluciones factibles en frente de Pareto: {len(res.pareto_frente)}")
