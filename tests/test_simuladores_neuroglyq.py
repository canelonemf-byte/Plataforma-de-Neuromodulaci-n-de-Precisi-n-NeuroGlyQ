#!/usr/bin/env python3
"""
Pruebas unitarias de los simuladores fisico-quimicos y del Algoritmo Maestro
Multiescala de NeuroGlyQ. Compatible con pytest y unittest.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algorithms.maestro_multiescala import ejecutar_algoritmo_maestro
from src.chem_bio_meta.rayleigh_plesset_meta import (
    ejecutar_desde_csv,
    estimar_indice_mecanico,
)
from src.quantum_core.zpe_kie_model import calcular_kie_desde_csv

CSV_PATH = ROOT_DIR / "data" / "parametros_simbolicos.csv"


class TestSimuladoresNeuroGlyQ(unittest.TestCase):
    def test_kie_desde_csv_en_rango_esperado(self) -> None:
        res = calcular_kie_desde_csv(csv_path=CSV_PATH, temperatura_k=310.15)
        self.assertGreater(res.zpe_ch_j, res.zpe_cd_j)
        self.assertGreaterEqual(res.kie_teorico, 3.0)
        self.assertLessEqual(res.kie_teorico, 7.0)

    def test_rayleigh_plesset_cavitacion_estable_y_mi(self) -> None:
        cort, deep = ejecutar_desde_csv(csv_path=CSV_PATH)
        self.assertTrue(cort.seguro_cavitacion_estable)
        self.assertTrue(deep.seguro_cavitacion_estable)
        self.assertLessEqual(cort.indice_mecanico_estimado, 0.5)
        self.assertGreater(cort.expansion_relativa, 1.0)
        self.assertLess(cort.expansion_relativa, 2.0)

    def test_indice_mecanico_valor_exacto(self) -> None:
        # A 0.3 MPa y 650 kHz (0.65 MHz): 0.3 / sqrt(0.65) ~ 0.3721
        mi = estimar_indice_mecanico(3.0e5, 6.5e5)
        self.assertAlmostEqual(mi, 0.3 / (0.65 ** 0.5), places=5)

    def test_algoritmo_maestro_multiescala_y_no_confirmados(self) -> None:
        rep = ejecutar_algoritmo_maestro(csv_path=CSV_PATH)
        self.assertEqual(rep.estado_seguridad, "SEGURO (MI <= 0.5)")
        self.assertIn("constante_cinetica_local", rep.parametros_no_confirmados)
        self.assertIn("temperatura_local_tejido", rep.parametros_no_confirmados)
        self.assertIn("eficacia_clinica_humana", rep.parametros_no_confirmados)
        self.assertGreaterEqual(rep.iteraciones_mpc, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
