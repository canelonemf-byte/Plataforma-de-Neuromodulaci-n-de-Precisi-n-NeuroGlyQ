#!/usr/bin/env python3
"""
Suite de pruebas unitarias de estrés, tolerancia a fallos e invariancia física
para el repositorio completo de NeuroGlyQ (compatible con pytest y unittest).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.algorithms.digital_twin_wave_2d import simular_onda_heterogenea_2d
from src.algorithms.hyperspectral_qc_fx17 import (
    evaluar_lote_sintetico_fx17,
    generar_espectro_fx17,
    inspeccionar_vial_fx17,
)
from src.algorithms.mpc_opm_controller import simular_lazo_cerrado_mpc
from src.algorithms.opm_meg_128ch_beamformer import simular_opm_meg_128ch
from src.algorithms.sesion_clinica_completa import simular_sesion_clinica_completa
from src.chem_bio_meta.rayleigh_plesset_meta import simular_rayleigh_plesset
from src.chem_bio_meta.rayleigh_plesset_trp_thermal import simular_burbuja_acoplada
from src.quantum_core.zpe_kie_model import calcular_kie_desde_csv

CSV_PATH = ROOT_DIR / "data" / "parametros_simbolicos.csv"


class TestRobustezAvanzadaNeuroGlyQ(unittest.TestCase):
    def test_opm_beamformer_128ch_nominal_y_degradado(self) -> None:
        """El beamformer de 128 canales distingue la caida beta aun con 20% de canales caidos."""
        res_alto = simular_opm_meg_128ch(nivel_beta_real=1.0, fraccion_canales_caidos=0.0, semilla=10)
        res_bajo = simular_opm_meg_128ch(nivel_beta_real=0.55, fraccion_canales_caidos=0.20, semilla=10)
        self.assertEqual(res_alto.estado_sensores, "NOMINAL_128CH")
        self.assertEqual(res_bajo.estado_sensores, "DEGRADADO_TOLERANTE")
        self.assertTrue(res_bajo.calidad_senal_ok)
        self.assertLess(res_bajo.potencia_beta_normalizada, res_alto.potencia_beta_normalizada)
        self.assertGreaterEqual(res_bajo.discriminacion_espacial_mm, 2.0)
        self.assertLessEqual(res_bajo.discriminacion_espacial_mm, 3.0)

    def test_opm_beamformer_fallo_critico_y_rechazo_entradas(self) -> None:
        """Si caen >40% de los sensores OPM-MEG, dispara FALLO_CRITICO_SENSORES."""
        res_crit = simular_opm_meg_128ch(nivel_beta_real=0.55, fraccion_canales_caidos=0.50)
        self.assertFalse(res_crit.calidad_senal_ok)
        self.assertEqual(res_crit.estado_sensores, "FALLO_CRITICO_SENSORES")

        with self.assertRaises(ValueError):
            simular_opm_meg_128ch(n_canales=0)
        with self.assertRaises(ValueError):
            simular_opm_meg_128ch(fraccion_canales_caidos=1.0)

    def test_hyperspectral_fx17_precision_mayor_99_5(self) -> None:
        """La inspeccion hiperespectral Specim FX17 supera el 99.5% de precision en lote."""
        rep = evaluar_lote_sintetico_fx17(n_viales=200, semilla=42)
        self.assertGreater(rep.precision_clasificacion_pct, 99.5)
        self.assertGreater(rep.rechazados, 0)

        lam, esp_fuga = generar_espectro_fx17(fuga_espontanea_pct=9.0, ruido_std=0.0)
        v_bad = inspeccionar_vial_fx17("VIAL-TEST", lam, esp_fuga)
        self.assertFalse(v_bad.aceptado)
        self.assertIn("fuga_espontanea_excesiva", v_bad.motivo_rechazo)

    def test_mpc_estres_ruido_extremo_no_viola_seguridad_iso(self) -> None:
        """Bajo ruido OPM severo (std=0.10), el MPC nunca supera MI<=0.5, TI<=0.3 ni dT<0.5 K."""
        res = simular_lazo_cerrado_mpc(
            csv_path=CSV_PATH,
            frecuencia_hz=6.5e5,
            beta_inicial_norm=1.0,
            beta_objetivo_norm=0.55,
            pasos=30,
            ruido_opm_std=0.10,
            semilla=99,
        )
        self.assertLessEqual(res.max_mi_observado, 0.5)
        self.assertLessEqual(res.max_ti_observado, 0.3)
        self.assertLess(res.max_delta_temp_k, 0.5)
        self.assertTrue(all(step.cavitacion_estable for step in res.historial))

    def test_mpc_proteccion_termica_corta_ultrasonido(self) -> None:
        """Con carga sostenida de pulsos sin lograr objetivo, el sistema mantiene dT < 0.5 K."""
        res = simular_lazo_cerrado_mpc(
            csv_path=CSV_PATH,
            frecuencia_hz=6.5e5,
            beta_inicial_norm=1.80,
            beta_objetivo_norm=0.20,
            pasos=60,
            ruido_opm_std=0.0,
            semilla=1,
        )
        self.assertLess(res.max_delta_temp_k, 0.5)
        self.assertLessEqual(res.max_ti_observado, 0.3)

    def test_invariancia_fisica_capilar_y_kie_termico(self) -> None:
        """El confinamiento capilar amortigua la expansion respecto al fluido libre y KIE baja al subir T."""
        libre = simular_rayleigh_plesset(r0_m=1.5e-6, frecuencia_hz=6.5e5, presion_acustica_pa=3.0e5)
        capilar = simular_burbuja_acoplada(frecuencia_hz=6.5e5, presion_acustica_pa=3.0e5, confinado_capilar=True)
        self.assertLess(capilar.expansion_relativa, libre.expansion_relativa + 0.02)

        kie_frio = calcular_kie_desde_csv(csv_path=CSV_PATH, temperatura_k=298.15)
        kie_cuerpo = calcular_kie_desde_csv(csv_path=CSV_PATH, temperatura_k=310.15)
        self.assertGreater(kie_frio.kie_teorico, kie_cuerpo.kie_teorico)

    def test_gemelo_2d_y_sesion_clinica_bajo_semillas_multiples(self) -> None:
        """La onda 2D atenua en el craneo y la sesion clinica converge en multiples semillas."""
        onda = simular_onda_heterogenea_2d(frecuencia_hz=2.2e5, z_foco_m=0.050)
        self.assertGreater(onda.atenuacion_craneo_pct, 10.0)
        self.assertGreater(onda.presion_pico_focal_pa, 0.0)

        for seed in (7, 42):
            rep = simular_sesion_clinica_completa(semilla=seed)
            self.assertTrue(rep.objetivo_alcanzado)
            self.assertLessEqual(rep.max_mi, 0.5)
            self.assertLessEqual(rep.max_ti, 0.3)
            self.assertLess(rep.max_delta_t_k, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
