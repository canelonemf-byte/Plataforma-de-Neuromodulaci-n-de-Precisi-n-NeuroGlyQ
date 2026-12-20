#!/usr/bin/env python3
"""
Bloque A / Metamateriales Acusticos (Generador CAD / STL 3D):
Calcula el perfil de fase hiperbolico inverso para enfocar ondas de 220 kHz
a z_f = 50 mm (c_cerebro = 1540 m/s) y genera una malla 3D en formato .STL
de un sector representativo (matriz 5x5 de resonadores de Helmholtz) lista
para inspeccion CAD o impresion 2PP/SLA.

Usa trimesh si esta instalado y conmuta automaticamente a un exportador STL
nativo en NumPy puro si trimesh no esta disponible en el PC/CI.

Nota de escala [DISEÑO]:
La lente clinica completa (diametro 50 mm) integra ~50,000 resonadores de
Helmholtz a resolucion 200 nm XY / 500 nm Z. Este modulo genera el sector
parametrico unitario (5x5 celdas) para verificacion geometrica en CAD sin
saturar la memoria de un PC estandar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

try:
    import trimesh

    HAS_TRIMESH = True
except ImportError:
    trimesh = None  # type: ignore[assignment]
    HAS_TRIMESH = False


@dataclass(frozen=True)
class LensCADSummary:
    n_resonadores_sector: int
    frecuencia_hz: float
    foco_objetivo_m: float
    espesor_base_mm: float
    profundidad_min_mm: float
    profundidad_max_mm: float
    num_vertices: int
    num_caras: int
    volumen_mm3: float


@dataclass(frozen=True)
class SimpleMesh:
    """Contenedor ligero de malla 3D compatible cuando trimesh no esta instalado."""

    vertices: np.ndarray
    faces: np.ndarray
    volume: float


def _caja_triangulada(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _escribir_stl_ascii(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines: List[str] = ["solid neuroglyq_helmholtz_sector"]
    for f in faces:
        v0, v1, v2 = vertices[f[0]], vertices[f[1]], vertices[f[2]]
        n = np.cross(v1 - v0, v2 - v0)
        norm = float(np.linalg.norm(n))
        if norm > 1e-12:
            n = n / norm
        else:
            n = np.array([0.0, 0.0, 1.0])
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.6e} {v0[1]:.6e} {v0[2]:.6e}")
        lines.append(f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}")
        lines.append(f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid neuroglyq_helmholtz_sector\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def calcular_perfil_fase_hiperbolico(
    x_mm: float,
    y_mm: float,
    frecuencia_hz: float = 2.2e5,
    z_foco_m: float = 0.050,
    c_m_s: float = 1540.0,
) -> float:
    """
    Devuelve la fase requerida en [0, 2*pi) para enfoque hiperbolico:
      phi(r) = -(2*pi*f / c) * (sqrt(r^2 + z_f^2) - z_f) mod 2*pi
    """
    if frecuencia_hz <= 0 or z_foco_m <= 0 or c_m_s <= 0:
        raise ValueError("Parametros fisicos deben ser positivos.")
    r_m = math.hypot(x_mm, y_mm) / 1e3
    k = 2.0 * math.pi * frecuencia_hz / c_m_s
    delta_l = math.sqrt(r_m ** 2 + z_foco_m ** 2) - z_foco_m
    fase = (k * delta_l) % (2.0 * math.pi)
    return fase


def generar_sector_lente_stl(
    output_stl: Path | None = None,
    n_lado: int = 5,
    paso_celda_mm: float = 1.2,
    frecuencia_hz: float = 2.2e5,
    z_foco_m: float = 0.050,
    forzar_nativo: bool = False,
) -> Tuple[Any, LensCADSummary]:
    """
    Construye una malla 3D de un sector de lente plana (placa base + paredes
    de cavidad de Helmholtz moduladas por el perfil de fase hiperbolico).
    """
    if n_lado <= 0 or paso_celda_mm <= 0:
        raise ValueError("n_lado y paso_celda_mm deben ser positivos.")

    ancho_mm = n_lado * paso_celda_mm
    espesor_base_mm = 0.8
    coords = np.linspace(-0.5 * (n_lado - 1) * paso_celda_mm, 0.5 * (n_lado - 1) * paso_celda_mm, n_lado)
    pared = 0.16 * paso_celda_mm
    hueco = paso_celda_mm - 2.0 * pared

    cajas = [(0.0, 0.0, espesor_base_mm / 2.0, ancho_mm, ancho_mm, espesor_base_mm)]
    profundidades = []

    for cx in coords:
        for cy in coords:
            fase = calcular_perfil_fase_hiperbolico(float(cx), float(cy), frecuencia_hz, z_foco_m)
            altura_cav = 0.6 + 1.4 * (fase / (2.0 * math.pi))
            profundidades.append(altura_cav)
            zc = espesor_base_mm + altura_cav / 2.0
            cajas.append((float(cx), float(cy + 0.5 * (hueco + pared)), zc, paso_celda_mm, pared, altura_cav))
            cajas.append((float(cx), float(cy - 0.5 * (hueco + pared)), zc, paso_celda_mm, pared, altura_cav))
            cajas.append((float(cx + 0.5 * (hueco + pared)), float(cy), zc, pared, hueco, altura_cav))
            cajas.append((float(cx - 0.5 * (hueco + pared)), float(cy), zc, pared, hueco, altura_cav))

    if HAS_TRIMESH and not forzar_nativo:
        partes = []
        for cx, cy, cz, sx, sy, sz in cajas:
            box = trimesh.creation.box(extents=[sx, sy, sz])
            box.apply_translation([cx, cy, cz])
            partes.append(box)
        malla: Any = trimesh.util.concatenate(partes)
        if output_stl is not None:
            output_stl.parent.mkdir(parents=True, exist_ok=True)
            malla.export(str(output_stl))
    else:
        all_v = []
        all_f = []
        offset = 0
        vol_total = 0.0
        for cx, cy, cz, sx, sy, sz in cajas:
            v, f = _caja_triangulada(cx, cy, cz, sx, sy, sz)
            all_v.append(v)
            all_f.append(f + offset)
            offset += len(v)
            vol_total += sx * sy * sz
        verts = np.vstack(all_v)
        faces = np.vstack(all_f)
        malla = SimpleMesh(vertices=verts, faces=faces, volume=float(vol_total))
        if output_stl is not None:
            output_stl.parent.mkdir(parents=True, exist_ok=True)
            _escribir_stl_ascii(output_stl, verts, faces)

    resumen = LensCADSummary(
        n_resonadores_sector=n_lado * n_lado,
        frecuencia_hz=frecuencia_hz,
        foco_objetivo_m=z_foco_m,
        espesor_base_mm=espesor_base_mm,
        profundidad_min_mm=float(min(profundidades)),
        profundidad_max_mm=float(max(profundidades)),
        num_vertices=int(len(malla.vertices)),
        num_caras=int(len(malla.faces)),
        volumen_mm3=float(malla.volume),
    )
    return malla, resumen


if __name__ == "__main__":
    stl_out = Path("docs/figures/neuroglyq_helmholtz_sector.stl")
    _, res = generar_sector_lente_stl(output_stl=stl_out)
    print("=== GENERADOR CAD/STL DE METAMATERIAL ACUSTICO (HELMHOLTZ) ===")
    print(f"Resonadores en sector: {res.n_resonadores_sector} | Frecuencia: {res.frecuencia_hz / 1e3:.0f} kHz")
    print(f"Altura de cavidades: [{res.profundidad_min_mm:.3f}, {res.profundidad_max_mm:.3f}] mm")
    print(f"Malla STL: {res.num_vertices} vertices | {res.num_caras} caras | Volumen={res.volumen_mm3:.2f} mm^3")
