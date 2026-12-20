#!/usr/bin/env python3
"""
Bloque D / DeepSeek Clinical Cortex — Modulo 4 (QA Hiperespectral Specim FX17):
Prototipo de vision artificial por espectroscopia NIR/SWIR (900-1700 nm)
para inspeccion automatizada de viales liofilizados de NeuroGlyQ (D2-Gly@MB).

Verifica criterios de liberacion de lote GMP:
  - Carga de D2-Gly: 4.75 - 5.25 mg/vial
  - Pureza isotopica: >= 99.8% (relacion de picos C-D vs C-H)
  - Diametro medio D50: 2.5 - 3.5 um
  - Liberacion espontanea sin ultrasonido: < 5%

Todas las magnitudes operan en unidades SI o especificaciones GMP declaradas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class VialInspectionResult:
    vial_id: str
    carga_estimada_mg: float
    pureza_isotopica_pct: float
    fuga_espontanea_pct: float
    d50_um: float
    aceptado: bool
    motivo_rechazo: str


@dataclass(frozen=True)
class BatchQAReport:
    total_viales: int
    aceptados: int
    rechazados: int
    precision_clasificacion_pct: float
    resultados: List[VialInspectionResult]


def generar_espectro_fx17(
    carga_mg: float = 5.0,
    pureza_isotopica_pct: float = 99.9,
    fuga_espontanea_pct: float = 1.8,
    d50_um: float = 3.0,
    ruido_std: float = 0.002,
    semilla: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Genera un espectro sintetico Specim FX17 (224 bandas entre 900 y 1700 nm)
    con bandas caracteristicas de sobretonos C-D (~1560 nm), C-H residual (~1190 nm),
    dispersion lipida dependiente de D50 y firma de hidrolisis del tioester.
    """
    if carga_mg < 0 or not (0.0 <= pureza_isotopica_pct <= 100.0) or not (0.0 <= fuga_espontanea_pct <= 100.0) or d50_um <= 0:
        raise ValueError("Parametros del vial fuera de rango fisico valido.")

    rng = np.random.default_rng(semilla)
    lambdas_nm = np.linspace(900.0, 1700.0, 224)

    # Sobretono C-D proporcional a carga deuterada
    frac_d = pureza_isotopica_pct / 100.0
    frac_h = 1.0 - frac_d
    pico_cd = (carga_mg / 5.0) * frac_d * 0.65 * np.exp(-0.5 * ((lambdas_nm - 1560.0) / 18.0) ** 2)
    # Sobretono C-H residual (impureza Glicina-H2)
    pico_ch = (carga_mg / 5.0) * frac_h * 3.5 * np.exp(-0.5 * ((lambdas_nm - 1190.0) / 15.0) ** 2)
    # Firma de ruptura prematura del enlace tioester (~1415 nm)
    pico_fuga = (fuga_espontanea_pct / 100.0) * 1.2 * np.exp(-0.5 * ((lambdas_nm - 1415.0) / 16.0) ** 2)
    # Linea base de dispersion de Mie (sensible a tamano D50)
    base_mie = 0.12 + 0.04 * (d50_um - 3.0) + 0.015 * ((lambdas_nm - 900.0) / 800.0)

    espectro = base_mie + pico_cd + pico_ch + pico_fuga + rng.normal(0.0, ruido_std, size=lambdas_nm.shape)
    return lambdas_nm, np.clip(espectro, 0.0, None)


def inspeccionar_vial_fx17(
    vial_id: str,
    lambdas_nm: np.ndarray,
    espectro: np.ndarray,
) -> VialInspectionResult:
    """Clasifica un vial a partir de su espectro hiperespectral FX17."""
    if len(lambdas_nm) != len(espectro) or len(lambdas_nm) < 50:
        raise ValueError("Espectro FX17 invalido o incompleto.")

    # Estimacion de linea base fuera de picos (950-1050 nm)
    idx_base = (lambdas_nm >= 950.0) & (lambdas_nm <= 1050.0)
    base_est = float(np.mean(espectro[idx_base]))
    d50_est = 3.0 + (base_est - 0.122) / 0.04

    idx_cd = int(np.argmin(np.abs(lambdas_nm - 1560.0)))
    idx_ch = int(np.argmin(np.abs(lambdas_nm - 1190.0)))
    idx_fuga = int(np.argmin(np.abs(lambdas_nm - 1415.0)))

    base_cd = base_est + 0.015 * ((1560.0 - 900.0) / 800.0)
    base_ch = base_est + 0.015 * ((1190.0 - 900.0) / 800.0)
    base_fuga = base_est + 0.015 * ((1415.0 - 900.0) / 800.0)

    amp_cd = max(0.0, float(espectro[idx_cd]) - base_cd)
    amp_ch = max(0.0, float(espectro[idx_ch]) - base_ch)
    amp_fuga = max(0.0, float(espectro[idx_fuga]) - base_fuga)

    carga_est = 5.0 * (amp_cd / 0.65)
    frac_h_est = amp_ch / max(3.5 * (carga_est / 5.0), 1e-6)
    pureza_est = max(0.0, min(100.0, (1.0 - frac_h_est) * 100.0))
    fuga_est = max(0.0, (amp_fuga / 1.2) * 100.0)

    motivos: List[str] = []
    if not (4.75 <= carga_est <= 5.25):
        motivos.append("carga_fuera_de_rango")
    if pureza_est < 99.8:
        motivos.append("pureza_isotopica_baja")
    if fuga_est >= 5.0:
        motivos.append("fuga_espontanea_excesiva")
    if not (2.5 <= d50_est <= 3.5):
        motivos.append("diametro_d50_fuera_de_especificacion")

    aceptado = len(motivos) == 0
    return VialInspectionResult(
        vial_id=vial_id,
        carga_estimada_mg=carga_est,
        pureza_isotopica_pct=pureza_est,
        fuga_espontanea_pct=fuga_est,
        d50_um=d50_est,
        aceptado=aceptado,
        motivo_rechazo="OK" if aceptado else ",".join(motivos),
    )


def evaluar_lote_sintetico_fx17(n_viales: int = 200, semilla: int = 42) -> BatchQAReport:
    """Evalua un lote mixto (viales conformes y defectuosos) midiendo precision > 99.5%."""
    if n_viales <= 0:
        raise ValueError("n_viales debe ser positivo.")

    rng = np.random.default_rng(semilla)
    resultados: List[VialInspectionResult] = []
    aciertos = 0

    for i in range(n_viales):
        es_defectuoso = (i % 5 == 0)  # 20% defectuosos
        if not es_defectuoso:
            carga = float(rng.uniform(4.85, 5.15))
            pureza = float(rng.uniform(99.88, 99.98))
            fuga = float(rng.uniform(0.5, 3.0))
            d50 = float(rng.uniform(2.75, 3.25))
            esperado_ok = True
        else:
            tipo = i % 4
            carga = 4.20 if tipo == 0 else 5.00
            pureza = 98.50 if tipo == 1 else 99.92
            fuga = 8.50 if tipo == 2 else 1.50
            d50 = 4.10 if tipo == 3 else 3.00
            esperado_ok = False

        lam, esp = generar_espectro_fx17(
            carga_mg=carga,
            pureza_isotopica_pct=pureza,
            fuga_espontanea_pct=fuga,
            d50_um=d50,
            ruido_std=0.0015,
            semilla=semilla + i,
        )
        res = inspeccionar_vial_fx17(f"VIAL-{i+1:03d}", lam, esp)
        resultados.append(res)
        if res.aceptado == esperado_ok:
            aciertos += 1

    aceptados = sum(1 for r in resultados if r.aceptado)
    precision = (aciertos / n_viales) * 100.0
    return BatchQAReport(
        total_viales=n_viales,
        aceptados=aceptados,
        rechazados=n_viales - aceptados,
        precision_clasificacion_pct=precision,
        resultados=resultados,
    )


if __name__ == "__main__":
    rep = evaluar_lote_sintetico_fx17()
    print("=== QA HIPERESPECTRAL SPECIM FX17 (DEEPSEEK CLINICAL CORTEX) ===")
    print(f"Viales: {rep.total_viales} | Aceptados: {rep.aceptados} | Rechazados: {rep.rechazados}")
    print(f"Precision de clasificacion: {rep.precision_clasificacion_pct:.2f}% (objetivo > 99.5%)")
