#!/usr/bin/env python3
"""
Pruebas unitarias ampliadas de los simuladores fisico-quimicos, del Algoritmo
Maestro Multiescala y del controlador en lazo cerrado MPC + OPM-MEG de NeuroGlyQ.
Compatible con pytest y unittest.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algorithms.maestro_multiescala import ejecutar_algoritmo_maestro
from src.algorithms.mpc_opm_controller import (
    calcular_presion_max_segura_pa,
    simular_lazo_cerrado_mpc,
)
from src.chem_bio_meta.rayleigh_plesset_meta import (
    ejecutar_desde_csv,
    estimar_indice_mecanico,
    simular_rayleigh_plesset,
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
        mi = estimar_indice_mecanico(3.0e5, 6.5e5)
        self.assertAlmostEqual(mi, 0.3 / (0.65 ** 0.5), places=5)

    def test_algoritmo_maestro_multiescala_y_no_confirmados(self) -> None:
        rep = ejecutar_algoritmo_maestro(csv_path=CSV_PATH)
        self.assertEqual(rep.estado_seguridad, "SEGURO (MI <= 0.5)")
        self.assertIn("constante_cinetica_local", rep.parametros_no_confirmados)
        self.assertIn("temperatura_local_tejido", rep.parametros_no_confirmados)
        self.assertIn("eficacia_clinica_humana", rep.parametros_no_confirmados)
        self.assertGreaterEqual(rep.iteraciones_mpc, 1)

    def test_rayleigh_plesset_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            simular_rayleigh_plesset(r0_m=0.0, frecuencia_hz=6.5e5, presion_acustica_pa=3.0e5)
        with self.assertRaises(ValueError):
            simular_rayleigh_plesset(r0_m=1.5e-6, frecuencia_hz=-100.0, presion_acustica_pa=3.0e5)
        with self.assertRaises(ValueError):
            estimar_indice_mecanico(-1.0, 6.5e5)
        with self.assertRaises(ValueError):
            estimar_indice_mecanico(3.0e5, 0.0)

    def test_deep_frequency_exceeds_mi_at_nominal_pressure(self) -> None:
        """A 220 kHz y 0.30 MPa, MI supera 0.5 (~0.640), exigiendo reduccion de presion."""
        _, deep = ejecutar_desde_csv(csv_path=CSV_PATH)
        self.assertGreater(deep.indice_mecanico_estimado, 0.5)
        p_segura = calcular_presion_max_segura_pa(2.2e5, mi_max=0.5)
        self.assertLess(p_segura, 2.4e5)
        self.assertLessEqual(estimar_indice_mecanico(p_segura, 2.2e5), 0.5 + 1e-12)

    def test_mpc_controller_converges_and_respects_safety_limits(self) -> None:
        """El prototipo MPC (650 kHz) reduce la banda beta manteniendo MI<=0.5, TI<=0.3 y dT<0.5 K."""
        res = simular_lazo_cerrado_mpc(
            csv_path=CSV_PATH,
            beta_inicial_norm=1.0,
            beta_objetivo_norm=0.55,
            pasos=20,
            ruido_opm_std=0.015,
            semilla=42,
        )
        self.assertTrue(res.objetivo_alcanzado)
        self.assertLess(res.beta_final_norm, res.beta_inicial_norm)
        self.assertLessEqual(res.max_mi_observado, 0.5)
        self.assertLessEqual(res.max_ti_observado, 0.3)
        self.assertLess(res.max_delta_temp_k, 0.5)
        self.assertTrue(all(step.cavitacion_estable for step in res.historial))

    def test_mpc_controller_caps_pressure_at_220khz_deep_target(self) -> None:
        """A 220 kHz el MPC satura la presion automaticamente para no exceder MI=0.5."""
        res_deep = simular_lazo_cerrado_mpc(
            csv_path=CSV_PATH,
            frecuencia_hz=2.2e5,
            beta_inicial_norm=1.0,
            beta_objetivo_norm=0.60,
            pasos=15,
            ruido_opm_std=0.01,
            semilla=7,
        )
        self.assertLessEqual(res_deep.max_mi_observado, 0.5)
        self.assertLess(res_deep.presion_max_permitida_pa, 2.4e5)
        self.assertTrue(all(step.cavitacion_estable for step in res_deep.historial))

    def test_mpc_controller_pauses_on_achieved_target_and_rejects_bad_inputs(self) -> None:
        res_pausa = simular_lazo_cerrado_mpc(
            csv_path=CSV_PATH,
            beta_inicial_norm=0.59,
            beta_objetivo_norm=0.58,
            pasos=3,
            ruido_opm_std=0.0,
        )
        self.assertEqual(res_pausa.historial[-1].presion_comandada_pa, 0.0)
        self.assertEqual(res_pausa.historial[-1].estado_control, "OBJETIVO_ALCANZADO_PAUSA")

        with self.assertRaises(ValueError):
            simular_lazo_cerrado_mpc(csv_path=CSV_PATH, pasos=0)
        with self.assertRaises(ValueError):
            simular_lazo_cerrado_mpc(csv_path=CSV_PATH, ruido_opm_std=-0.1)
        with self.assertRaises(ValueError):
            simular_lazo_cerrado_mpc(csv_path=CSV_PATH, beta_inicial_norm=0.5, beta_objetivo_norm=0.6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
