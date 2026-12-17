#!/usr/bin/env python3
"""
Bloque B / QMETA-CHEM: Modelo fisico-quimico de Energia de Punto Cero (ZPE)
y Efecto Isotopico Cinetico (KIE) para glicina deuterada (D2-Gly) en NeuroGlyQ.

Trabaja estrictamente en unidades del Sistema Internacional (SI) y lee los
parametros simbolicos desde data/parametros_simbolicos.csv.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

# Constantes exactas del Sistema Internacional (SI 2019)
H_PLANCK = 6.62607015e-34      # J * s
C_LIGHT = 2.99792458e8         # m / s
K_BOLTZMANN = 1.380649e-23     # J / K
N_AVOGADRO = 6.02214076e23     # mol^-1


@dataclass(frozen=True)
class KIEResult:
    temperatura_k: float
    nu_ch_m_inv: float
    nu_cd_m_inv: float
    zpe_ch_j: float
    zpe_cd_j: float
    delta_zpe_j_mol: float
    kie_teorico: float
    evidencia: str


def cargar_parametros_csv(csv_path: Path) -> Dict[str, Dict[str, str]]:
    """Carga la tabla canonica de parametros en un diccionario indexado por variable."""
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontro el archivo de parametros: {csv_path}")
    params: Dict[str, Dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            params[row["variable"].strip()] = {k: (v or "").strip() for k, v in row.items()}
    return params


def calcular_zpe_desde_numero_onda(numero_onda_m_inv: float) -> float:
    """
    Calcula la Energia de Punto Cero (E_ZPE = 0.5 * h * c * nu_tilde) en Julios (J)
    a partir del numero de onda en m^-1.
    """
    if numero_onda_m_inv <= 0:
        raise ValueError("El numero de onda debe ser positivo en m^-1.")
    return 0.5 * H_PLANCK * C_LIGHT * numero_onda_m_inv


def calcular_kie_desde_csv(
    csv_path: Path = Path("data/parametros_simbolicos.csv"),
    temperatura_k: float = 310.15,
) -> KIEResult:
    """
    Calcula el Efecto Isotopico Cinetico (KIE = k_H / k_D) usando las frecuencias
    vibracionales C-H y C-D registradas en parametros_simbolicos.csv.
    """
    if temperatura_k <= 0:
        raise ValueError("La temperatura debe ser positiva en Kelvin (K).")

    params = cargar_parametros_csv(csv_path)
    nu_ch = float(params["frecuencia_vibracional_ch"]["valor_o_rango_simbolico"])
    nu_cd = float(params["frecuencia_vibracional_cd"]["valor_o_rango_simbolico"])

    zpe_ch = calcular_zpe_desde_numero_onda(nu_ch)
    zpe_cd = calcular_zpe_desde_numero_onda(nu_cd)
    delta_zpe_mol = (zpe_ch - zpe_cd) * N_AVOGADRO

    exponente = (zpe_ch - zpe_cd) / (K_BOLTZMANN * temperatura_k)
    kie = math.exp(exponente)

    return KIEResult(
        temperatura_k=temperatura_k,
        nu_ch_m_inv=nu_ch,
        nu_cd_m_inv=nu_cd,
        zpe_ch_j=zpe_ch,
        zpe_cd_j=zpe_cd,
        delta_zpe_j_mol=delta_zpe_mol,
        kie_teorico=kie,
        evidencia="MODELO (basado en frecuencias C-H/C-D [HECHO] a T=310.15 K)",
    )


if __name__ == "__main__":
    res = calcular_kie_desde_csv()
    print(f"ZPE(C-H): {res.zpe_ch_j:.4e} J | ZPE(C-D): {res.zpe_cd_j:.4e} J")
    print(f"Delta ZPE: {res.delta_zpe_j_mol / 1000.0:.2f} kJ/mol")
    print(f"KIE teorico (T={res.temperatura_k} K): {res.kie_teorico:.2f} [{res.evidencia}]")
