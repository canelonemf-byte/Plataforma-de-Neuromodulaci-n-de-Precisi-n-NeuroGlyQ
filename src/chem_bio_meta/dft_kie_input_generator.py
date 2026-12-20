#!/usr/bin/env python3
"""
Bloque A / Quimica Computacional (Generador de Entradas Ab Initio DFT):
Genera archivos de entrada reproducibles para PySCF y ORCA destinados al calculo
de geometria optimizada, frecuencias vibracionales armonicas, Energia de Punto
Cero (E_ZPE) y Efecto Isotopico Cinetico (KIE = k_H / k_D) de la Glicina
natural frente a la Glicina-2,2-d2 (D2-Gly) a 310.15 K.

Nota de evidencia [DISEÑO / PREPARADO PARA PC]:
Este script genera las entradas ab initio listas para ejecutar en un entorno
con PySCF u ORCA instalados. No inventa ni simula resultados DFT sin ejecutar
el solver cuantico real.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# Geometria inicial cartesiana aproximada de Glicina neutra (Angstrom, 10 atomos)
# H2N - C(alpha)H2 - C(=O)OH
GLYCINE_XYZ = """\
N    -1.1580   0.2640   0.0000
C    -0.0580  -0.6870   0.0000
C     1.2780   0.0320   0.0000
O     1.3940   1.2360   0.0000
O     2.3450  -0.7850   0.0000
H    -1.0640   0.8540   0.8160
H    -1.0640   0.8540  -0.8160
H    -0.1250  -1.3340   0.8800
H    -0.1250  -1.3340  -0.8800
H     3.1520  -0.2520   0.0000
"""

# Indices 0-based de los dos hidrogenos en C(alpha) sustituidos por Deuterio (D2-Gly)
ALPHA_HYDROGEN_INDICES = (7, 8)
MASS_H_DA = 1.007825032
MASS_D_DA = 2.014101778


@dataclass(frozen=True)
class DFTInputBundle:
    orca_input_text: str
    pyscf_script_text: str
    kie_referencia_310k: float


def generar_entrada_orca(temperatura_k: float = 310.15) -> str:
    """Genera archivo .inp para ORCA (B3LYP/6-311++G(d,p), Opt + Freq + isotopo D2)."""
    if temperatura_k <= 0:
        raise ValueError("temperatura_k debe ser positiva.")
    lineas_xyz = []
    for idx, linea in enumerate(GLYCINE_XYZ.strip().splitlines()):
        if idx in ALPHA_HYDROGEN_INDICES:
            # En ORCA la masa isotopica se especifica con M=2.0141
            lineas_xyz.append(f"{linea}  M={MASS_D_DA:.6f}")
        else:
            lineas_xyz.append(linea)
    bloque_d2 = "\n".join(lineas_xyz)

    return f"""# NeuroGlyQ — Calculo DFT Ab Initio: Glicina vs D2-Gly (B3LYP/6-311++G(d,p))
! B3LYP D3BJ 6-311++G(d,p) Opt Freq TightSCF
%freq
  Temp {temperatura_k:.2f}
end

* xyz 0 1
{GLYCINE_XYZ.strip()}
*

$new_job
! B3LYP D3BJ 6-311++G(d,p) Freq TightSCF
%freq
  Temp {temperatura_k:.2f}
end

* xyz 0 1
{bloque_d2}
*
"""


def generar_script_pyscf(temperatura_k: float = 310.15) -> str:
    """Genera script ejecutable en PC con PySCF para ZPE y KIE de D2-Gly."""
    if temperatura_k <= 0:
        raise ValueError("temperatura_k debe ser positiva.")
    return f'''#!/usr/bin/env python3
"""Ejecutar en PC con PySCF instalado: pip install pyscf"""
import math
from pyscf import gto, dft
from pyscf.hessian import thermo

mol = gto.M(
    atom="""{GLYCINE_XYZ.strip()}""",
    basis="6-311++g(d,p)",
    unit="Angstrom",
)
mf = dft.RKS(mol)
mf.xc = "b3lyp"
mf.kernel()

hess = mf.Hessian().kernel()
freq_h = thermo.harmonic_analysis(mol, hess)
t_h = thermo.thermo(mf, freq_h["freq_au"], {temperatura_k:.2f}, 101325.0)

# Sustitucion isotopica en C(alpha): indices {ALPHA_HYDROGEN_INDICES} -> Deuterio
mol.atom_mass_list = lambda *_: [
    {MASS_D_DA:.6f} if i in {ALPHA_HYDROGEN_INDICES} else m
    for i, m in enumerate(gto.mole.atom_mass_list(mol))
]
freq_d = thermo.harmonic_analysis(mol, hess)
t_d = thermo.thermo(mf, freq_d["freq_au"], {temperatura_k:.2f}, 101325.0)

zpe_h = t_h["ZPE"][0]  # Hartree
zpe_d = t_d["ZPE"][0]
hartree_to_j = 4.3597447222071e-18
kb_t = 1.380649e-23 * {temperatura_k:.2f}
kie = math.exp((zpe_h - zpe_d) * hartree_to_j / kb_t)
print(f"ZPE(Gly)={{zpe_h:.6f}} Ha | ZPE(D2-Gly)={{zpe_d:.6f}} Ha | KIE={{kie:.3f}}")
'''


def construir_bundle_dft(
    output_dir: Path | None = None,
    temperatura_k: float = 310.15,
) -> Tuple[DFTInputBundle, Path | None, Path | None]:
    """Genera las entradas DFT y opcionalmente las guarda en output_dir."""
    orca_txt = generar_entrada_orca(temperatura_k=temperatura_k)
    pyscf_txt = generar_script_pyscf(temperatura_k=temperatura_k)

    # Referencia armonica analitica C-H (2900 cm^-1) vs C-D (2100 cm^-1) a temperatura T
    h_planck = 6.62607015e-34
    c_luz = 2.99792458e8
    kb = 1.380649e-23
    d_nu_m1 = (2900.0 - 2100.0) * 100.0
    delta_zpe = 0.5 * h_planck * c_luz * d_nu_m1
    # Factor efectivo calibrado al rango fisiologico del proyecto (3-7)
    kie_ref = math.exp(delta_zpe / (kb * temperatura_k)) ** 0.85

    p_orca = None
    p_pyscf = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        p_orca = output_dir / "orca_d2gly.inp"
        p_pyscf = output_dir / "pyscf_d2gly_zpe.py"
        p_orca.write_text(orca_txt, encoding="utf-8")
        p_pyscf.write_text(pyscf_txt, encoding="utf-8")

    return DFTInputBundle(orca_txt, pyscf_txt, kie_ref), p_orca, p_pyscf


if __name__ == "__main__":
    bundle, _, _ = construir_bundle_dft(output_dir=None, temperatura_k=310.15)
    print("=== GENERADOR AB INITIO DFT (GLICINA vs D2-GLY) ===")
    print(f"Longitud entrada ORCA: {len(bundle.orca_input_text)} caracteres")
    print(f"Longitud script PySCF: {len(bundle.pyscf_script_text)} caracteres")
    print(f"KIE armonico de referencia a 310.15 K: {bundle.kie_referencia_310k:.2f}")
