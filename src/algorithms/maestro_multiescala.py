#!/usr/bin/env python3
"""
Bloque C y D / ALGMATH-04 + ORQ-01:
Algoritmo Maestro Multiescala para NeuroGlyQ.

Flujo:
  1. Validacion SI de parametros simbolicos desde CSV.
  2. Acoplamiento directo: ZPE/KIE (quantum_core) + Rayleigh-Plesset (chem_bio_meta).
  3. Evaluacion del funcional objetivo J(theta) y restricciones de seguridad
     (MI, expansion relativa, Delta T).
  4. Emision de reporte de auditoria con trazabilidad de [NO_CONFIRMADO].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.chem_bio_meta.rayleigh_plesset_meta import (
    BubbleSimulationResult,
    simular_rayleigh_plesset,
)
from src.quantum_core.zpe_kie_model import (
    KIEResult,
    calcular_kie_desde_csv,
    cargar_parametros_csv,
)


@dataclass(frozen=True)
class MultiscaleAuditReport:
    kie_result: KIEResult
    bubble_result: BubbleSimulationResult
    presion_optima_pa: float
    funcional_objetivo_j: float
    iteraciones_mpc: int
    parametros_no_confirmados: List[str]
    estado_seguridad: str


def ejecutar_algoritmo_maestro(
    csv_path: Path = Path("data/parametros_simbolicos.csv"),
    objetivo_expansion: float = 1.15,
    tol_j: float = 1e-4,
    max_iter: int = 25,
) -> MultiscaleAuditReport:
    """
    Ejecuta el lazo de optimizacion del Algoritmo Maestro Multiescala ajustando
    la presion acustica P_- en torno a 0.3 MPa para lograr una oscilacion estable
    cercana a objetivo_expansion manteniendo MI <= 0.5 a 650 kHz.
    """
    params = cargar_parametros_csv(csv_path)
    no_confirmados = [
        var
        for var, info in params.items()
        if info.get("estado_evidencia") == "NO_CONFIRMADO"
        or info.get("valor_o_rango_simbolico") == "NO_CONFIRMADO"
    ]

    kie_res = calcular_kie_desde_csv(csv_path=csv_path)
    r0 = float(params["radio_equilibrio_mb"]["valor_o_rango_simbolico"])
    f_cort = float(params["frecuencia_cortical"]["valor_o_rango_simbolico"])

    # Busqueda iterativa de control (simulando lazo MPC sobre P_-)
    p_curr = 3.0e5  # 0.3 MPa inicial
    j_prev = float("inf")
    bubble_res = simular_rayleigh_plesset(r0_m=r0, frecuencia_hz=f_cort, presion_acustica_pa=p_curr)
    iters = 0

    for step in range(1, max_iter + 1):
        iters = step
        bubble_res = simular_rayleigh_plesset(r0_m=r0, frecuencia_hz=f_cort, presion_acustica_pa=p_curr)
        err_exp = bubble_res.expansion_relativa - objetivo_expansion
        penalizacion_mi = max(0.0, bubble_res.indice_mecanico_estimado - 0.5) * 10.0
        j_curr = (err_exp ** 2) + penalizacion_mi

        if abs(j_prev - j_curr) < tol_j and abs(err_exp) < 0.02:
            j_prev = j_curr
            break

        # Actualizacion proporcional acotada al rango de protocolo [0.25, 0.35] MPa
        p_curr = max(2.5e5, min(3.5e5, p_curr - 1.5e5 * err_exp))
        j_prev = j_curr

    estado = "SEGURO (MI <= 0.5)" if bubble_res.indice_mecanico_estimado <= 0.5 else "REVISAR_MI"

    return MultiscaleAuditReport(
        kie_result=kie_res,
        bubble_result=bubble_res,
        presion_optima_pa=p_curr,
        funcional_objetivo_j=j_prev,
        iteraciones_mpc=iters,
        parametros_no_confirmados=no_confirmados,
        estado_seguridad=estado,
    )


if __name__ == "__main__":
    rep = ejecutar_algoritmo_maestro()
    print("=== REPORTE ALGORITMO MAESTRO MULTIESCALA (NEUROGLYQ) ===")
    print(f"KIE teorico D2-Gly: {rep.kie_result.kie_teorico:.2f}")
    print(f"Presion acustica ajustada: {rep.presion_optima_pa / 1e6:.3f} MPa")
    print(f"Expansion relativa R_max/R0: {rep.bubble_result.expansion_relativa:.3f}")
    print(f"MI estimado (650 kHz): {rep.bubble_result.indice_mecanico_estimado:.3f} -> {rep.estado_seguridad}")
    print(f"Funcional objetivo J: {rep.funcional_objetivo_j:.6f} en {rep.iteraciones_mpc} iteraciones")
    print(f"Parametros marcados [NO_CONFIRMADO]: {rep.parametros_no_confirmados}")
