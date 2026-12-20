#!/usr/bin/env python3
"""
Pruebas unitarias para los modulos finales ejecutables en PC:
  1) Prototipo CNN 3D en PyTorch (segmentacion T1 -> mapas SI)
  2) Generador de entradas DFT Ab Initio (ORCA / PySCF) para Gly vs D2-Gly
  3) Generador CAD/STL 3D de resonadores de Helmholtz para lente de metamaterial
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algorithms.cnn3d_mri_segmenter import entrenar_y_evaluar_prototipo
from src.chem_bio_meta.dft_kie_input_generator import construir_bundle_dft
from src.chem_bio_meta.helmholtz_lens_cad_stl import generar_sector_lente_stl


class TestExtensionesPCNeuroGlyQ(unittest.TestCase):
    def test_cnn3d_segmenta_fantoma_y_genera_mapas_si(self) -> None:
        acc, mapas = entrenar_y_evaluar_prototipo(epochs=25, shape=(20, 20, 20), seed=42)
        self.assertGreaterEqual(acc, 0.85)
        self.assertEqual(mapas.labels.shape, (20, 20, 20))
        self.assertAlmostEqual(float(mapas.c_map_m_s.min()), 1480.0, places=1)
        self.assertAlmostEqual(float(mapas.c_map_m_s.max()), 2800.0, places=1)

    def test_generador_dft_orca_y_pyscf_valido(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle, p_orca, p_pyscf = construir_bundle_dft(output_dir=Path(tmp), temperatura_k=310.15)
            self.assertTrue(p_orca is not None and p_orca.exists())
            self.assertTrue(p_pyscf is not None and p_pyscf.exists())
            self.assertIn("M=2.014102", bundle.orca_input_text)
            self.assertIn("6-311++g(d,p)", bundle.pyscf_script_text)
            self.assertGreaterEqual(bundle.kie_referencia_310k, 3.0)
            self.assertLessEqual(bundle.kie_referencia_310k, 7.0)

    def test_generador_stl_lente_helmholtz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stl_path = Path(tmp) / "lente_test.stl"
            malla, res = generar_sector_lente_stl(output_stl=stl_path, n_lado=5)
            self.assertTrue(stl_path.exists())
            self.assertGreater(stl_path.stat().st_size, 1000)
            self.assertEqual(res.n_resonadores_sector, 25)
            self.assertGreater(res.volumen_mm3, 0.0)
            self.assertGreater(len(malla.faces), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
