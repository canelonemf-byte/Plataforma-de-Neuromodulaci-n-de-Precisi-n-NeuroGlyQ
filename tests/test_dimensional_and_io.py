#!/usr/bin/env python3
"""
Suite de pruebas unitarias ampliada (dimensionalidad, fisica basica, E/S y robustez)
para NeuroGlyQ. Compatible con pytest y ejecucion directa.
"""

from __future__ import annotations

import csv
import math
import re
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "parametros_simbolicos.csv"
BOTS_DIR = ROOT_DIR / "src" / "bots"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BOTS_DIR) not in sys.path:
    sys.path.insert(0, str(BOTS_DIR))

from src.quantum_core.zpe_kie_model import (
    calcular_kie_desde_csv,
    calcular_zpe_desde_numero_onda,
    cargar_parametros_csv,
)


class TestNeuroGlyQIOAndAudit(unittest.TestCase):
    """Pruebas de entrada/salida del CSV canonico, esquema y enlace con repo_auditor."""

    def test_csv_exists_and_has_expected_schema(self) -> None:
        self.assertTrue(CSV_PATH.exists(), f"No existe {CSV_PATH}")
        expected_cols = [
            "variable",
            "simbolo_latex",
            "unidad_si_o_adim",
            "estado_evidencia",
            "valor_o_rango_simbolico",
            "notas",
        ]
        with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, expected_cols)
            rows = list(reader)

        self.assertGreaterEqual(len(rows), 32)
        names = [r["variable"].strip() for r in rows]
        self.assertEqual(len(names), len(set(names)), "Hay variables duplicadas en el CSV")

        for r in rows:
            if r["estado_evidencia"].strip() == "NO_CONFIRMADO":
                self.assertEqual(
                    r["valor_o_rango_simbolico"].strip(),
                    "NO_CONFIRMADO",
                    f"Variable {r['variable']} no debe tener valor numerico",
                )

    def test_repo_auditor_passes_csv(self) -> None:
        import repo_auditor

        findings = repo_auditor.audit_csv(CSV_PATH)
        blocked = [f for f in findings if f[2] == "[BLOQUEAR]"]
        self.assertEqual(blocked, [], f"repo_auditor reporto bloqueos: {blocked}")

    def test_all_csv_numeric_ranges_are_parseable(self) -> None:
        """Verifica que toda variable con valor numerico o rango en el CSV sea parseable."""
        params = cargar_parametros_csv(CSV_PATH)
        num_pattern = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
        for var, info in params.items():
            val = info["valor_o_rango_simbolico"]
            if val in ("NO_CONFIRMADO", "simbolico"):
                continue
            nums = num_pattern.findall(val)
            self.assertGreaterEqual(
                len(nums),
                1,
                f"Variable '{var}' con valor '{val}' no contiene cifras parseables",
            )


class TestQuantumKIEAndRayleighPlesset(unittest.TestCase):
    """Pruebas fisicas, de coherencia dimensional SI y robustez ante entradas invalidas."""

    def _load_params(self) -> dict[str, dict[str, str]]:
        with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            return {row["variable"].strip(): row for row in csv.DictReader(f)}

    @staticmethod
    def _add_dim(*dims: tuple[int, int, int]) -> tuple[int, int, int]:
        return (
            sum(d[0] for d in dims),
            sum(d[1] for d in dims),
            sum(d[2] for d in dims),
        )

    @staticmethod
    def _sub_dim(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def test_zpe_and_kie_order_of_magnitude(self) -> None:
        params = self._load_params()
        nu_ch = float(params["frecuencia_vibracional_ch"]["valor_o_rango_simbolico"])
        nu_cd = float(params["frecuencia_vibracional_cd"]["valor_o_rango_simbolico"])

        h = 6.62607015e-34  # J*s
        c = 2.99792458e8    # m/s
        k_b = 1.380649e-23  # J/K
        temp_body = 310.15  # K (37 C)

        zpe_ch = 0.5 * h * c * nu_ch
        zpe_cd = 0.5 * h * c * nu_cd
        self.assertGreater(zpe_ch, zpe_cd)

        kie_teorico = math.exp((zpe_ch - zpe_cd) / (k_b * temp_body))
        self.assertGreaterEqual(kie_teorico, 3.0)
        self.assertLessEqual(kie_teorico, 7.0)

    def test_rayleigh_plesset_dimensional_consistency(self) -> None:
        """Verifica que los terminos fluidodinamicos tengan dimension de presion (kg*m^-1*s^-2)."""
        dim_presion = (1, -1, -2)
        dim_rho = (1, -3, 0)
        dim_r = (0, 1, 0)
        dim_r_dot = (0, 1, -1)
        dim_r_ddot = (0, 1, -2)
        dim_sigma = (1, 0, -2)
        dim_mu = (1, -1, -1)

        term_inercia = self._add_dim(dim_rho, dim_r, dim_r_ddot)
        term_cinetico = self._add_dim(dim_rho, dim_r_dot, dim_r_dot)
        term_tension_sup = self._sub_dim(dim_sigma, dim_r)
        term_viscoso = self._add_dim(dim_mu, self._sub_dim(dim_r_dot, dim_r))

        self.assertEqual(term_inercia, dim_presion)
        self.assertEqual(term_cinetico, dim_presion)
        self.assertEqual(term_tension_sup, dim_presion)
        self.assertEqual(term_viscoso, dim_presion)

    def test_rayleigh_plesset_shell_dimensional_consistency(self) -> None:
        """
        Verifica dimensionalmente los terminos de la cubierta fosfolipidica:
          - Elasticidad superficial: 2 * chi * (R/R0 - 1) / R -> [N/m] / [m] = Pa
          - Viscosidad superficial: 4 * kappa_s * R_dot / R^2 -> [kg/s] * [m/s] / [m^2] = Pa
        """
        dim_presion = (1, -1, -2)
        dim_r = (0, 1, 0)
        dim_r2 = (0, 2, 0)
        dim_r_dot = (0, 1, -1)
        dim_chi = (1, 0, -2)      # N/m = kg * s^-2
        dim_kappa_s = (1, 0, -1)  # kg * s^-1

        term_elasticidad = self._sub_dim(dim_chi, dim_r)
        term_visc_sup = self._sub_dim(self._add_dim(dim_kappa_s, dim_r_dot), dim_r2)

        self.assertEqual(term_elasticidad, dim_presion)
        self.assertEqual(term_visc_sup, dim_presion)

    def test_microbubble_and_half_life_bounds(self) -> None:
        params = self._load_params()
        r0 = float(params["radio_equilibrio_mb"]["valor_o_rango_simbolico"])
        self.assertAlmostEqual(2.0 * r0, 3.0e-6, places=12)

        h_parts = [float(x) for x in params["vida_media_h"]["valor_o_rango_simbolico"].split("-")]
        d_parts = [float(x) for x in params["vida_media_d"]["valor_o_rango_simbolico"].split("-")]
        self.assertGreater(min(d_parts), max(h_parts))

    def test_zpe_rejects_invalid_inputs_and_missing_csv(self) -> None:
        with self.assertRaises(ValueError):
            calcular_zpe_desde_numero_onda(0.0)
        with self.assertRaises(ValueError):
            calcular_zpe_desde_numero_onda(-2900.0)
        with self.assertRaises(ValueError):
            calcular_kie_desde_csv(csv_path=CSV_PATH, temperatura_k=0.0)
        with self.assertRaises(FileNotFoundError):
            cargar_parametros_csv(ROOT_DIR / "data" / "no_existe.csv")


if __name__ == "__main__":
    unittest.main(verbosity=2)
