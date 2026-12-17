#!/usr/bin/env python3
"""
Auditor pre-commit del consorcio cientifico (SUB-ORQ-AUDIT + BOT-GITHUB-05).
Verifica:
  1. UNIDADES_SI: validez de unidades SI y ausencia de cifras inventadas en NO_CONFIRMADO.
  2. EVIDENCIA: etiquetas validas {HECHO, MODELO, HIPOTESIS, NO_CONFIRMADO}.
  3. ECUACIONES: presencia de notacion LaTeX y definicion de simbolos en el CSV.
  4. LIMPIEZA_REPO: deteccion de archivos temporales y duplicados por hash SHA-256
     (excluyendo directorios de control internos como .git).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

VALID_EVIDENCE = {"HECHO", "MODELO", "HIPOTESIS", "NO_CONFIRMADO"}
FORBIDDEN_SUFFIXES = (".bak", ".tmp", ".log")
FORBIDDEN_NAMES = {".env", "__pycache__"}
IGNORED_DIRS = {".git", ".pytest_cache", ".venv", "venv"}
ALLOWED_SI_PATTERN = re.compile(
    r"^(1|Hz|Pa|m|s|K|kg|N|V|T|mol|J|W|C|A)(\^[-+]?[0-9]+(\.[0-9]+)?)?"
    r"(\*(1|Hz|Pa|m|s|K|kg|N|V|T|mol|J|W|C|A)(\^[-+]?[0-9]+(\.[0-9]+)?)?)*$"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_csv(csv_path: Path) -> List[Tuple[str, str, str, str]]:
    findings: List[Tuple[str, str, str, str]] = []
    required_cols = [
        "variable",
        "simbolo_latex",
        "unidad_si_o_adim",
        "estado_evidencia",
        "valor_o_rango_simbolico",
        "notas",
    ]

    if not csv_path.exists():
        findings.append(("UNIDADES_SI", str(csv_path), "[BLOQUEAR]", "Archivo CSV no encontrado"))
        return findings

    seen_vars: Dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != required_cols:
            findings.append(
                (
                    "UNIDADES_SI",
                    csv_path.name,
                    "[BLOQUEAR]",
                    f"Cabeceras invalidas. Esperado: {required_cols}",
                )
            )
            return findings

        row_count = 0
        for idx, row in enumerate(reader, start=2):
            row_count += 1
            var = (row.get("variable") or "").strip()
            sym = (row.get("simbolo_latex") or "").strip()
            unit = (row.get("unidad_si_o_adim") or "").strip()
            ev = (row.get("estado_evidencia") or "").strip()
            val = (row.get("valor_o_rango_simbolico") or "").strip()

            if not var:
                findings.append(("UNIDADES_SI", f"fila_{idx}", "[BLOQUEAR]", "Nombre de variable vacio"))
                continue

            if var in seen_vars:
                findings.append(
                    ("LIMPIEZA_REPO", var, "[BLOQUEAR]", f"Variable duplicada (filas {seen_vars[var]} y {idx})")
                )
            seen_vars[var] = idx

            if not sym:
                findings.append(("ECUACIONES", var, "[AJUSTAR]", "Falta simbolo_latex"))

            if not ALLOWED_SI_PATTERN.match(unit):
                findings.append(
                    ("UNIDADES_SI", var, "[AJUSTAR]", f"Unidad '{unit}' fuera de patron SI canonico")
                )

            if ev not in VALID_EVIDENCE:
                findings.append(
                    ("EVIDENCIA", var, "[BLOQUEAR]", f"Estado '{ev}' invalido; usar {sorted(VALID_EVIDENCE)}")
                )

            if ev == "NO_CONFIRMADO" and val != "NO_CONFIRMADO":
                findings.append(
                    ("EVIDENCIA", var, "[BLOQUEAR]", "Variable NO_CONFIRMADO no debe tener cifra numerica")
                )

    if not any(f[2] in ("[AJUSTAR]", "[BLOQUEAR]") for f in findings):
        findings.append(
            ("UNIDADES_SI", f"{csv_path.name} ({row_count} vars)", "[OK]", "Unidades SI y esquema validados")
        )
        findings.append(
            ("EVIDENCIA", f"{csv_path.name} ({row_count} vars)", "[OK]", "Etiquetas de evidencia conformes")
        )
        findings.append(
            ("ECUACIONES", f"{csv_path.name} ({row_count} vars)", "[OK]", "Simbolos LaTeX completos")
        )

    return findings


def audit_repo_tree(root_dir: Path) -> List[Tuple[str, str, str, str]]:
    findings: List[Tuple[str, str, str, str]] = []
    if not root_dir.exists():
        findings.append(("LIMPIEZA_REPO", str(root_dir), "[AJUSTAR]", "Directorio raiz no existe"))
        return findings

    hashes: Dict[str, Path] = {}
    duplicates: List[Tuple[Path, Path]] = []
    temp_files: List[Path] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        if "__pycache__" in dirnames:
            temp_files.append(Path(dirpath) / "__pycache__")
            dirnames.remove("__pycache__")
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fname in FORBIDDEN_NAMES or fname.endswith(FORBIDDEN_SUFFIXES):
                temp_files.append(fpath)
                continue
            digest = sha256_file(fpath)
            if digest in hashes:
                duplicates.append((hashes[digest], fpath))
            else:
                hashes[digest] = fpath

    for tf in temp_files:
        findings.append(("LIMPIEZA_REPO", tf.name, "[AJUSTAR]", "Eliminar archivo/directorio temporal antes de commit"))

    for orig, dup in duplicates:
        findings.append(
            ("LIMPIEZA_REPO", dup.name, "[AJUSTAR]", f"Contenido identico a '{orig.name}' (SHA-256 duplicado)")
        )

    if not temp_files and not duplicates:
        findings.append(("LIMPIEZA_REPO", str(root_dir), "[OK]", "Sin archivos temporales ni duplicados"))

    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Auditor pre-commit NeuroGlyQ / Consorcio Multiescala")
    parser.add_argument("--csv", type=Path, default=Path("data/parametros_simbolicos.csv"), help="Ruta al CSV de parametros")
    parser.add_argument("--root", type=Path, default=Path("."), help="Directorio raiz a auditar")
    args = parser.parse_args()

    all_findings = audit_csv(args.csv) + audit_repo_tree(args.root)

    print("| BLOQUE | ARCHIVO/VAR | ESTADO | CORRECCION |")
    print("| :--- | :--- | :--- | :--- |")
    for block, target, status, msg in all_findings:
        print(f"| {block} | {target} | {status} | {msg} |")

    has_block = any(s == "[BLOQUEAR]" for _, _, s, _ in all_findings)
    has_adjust = any(s == "[AJUSTAR]" for _, _, s, _ in all_findings)

    if has_block:
        verdict = "BLOCK"
        code = 1
    elif has_adjust:
        verdict = "PASS CONDICIONADO"
        code = 0
    else:
        verdict = "PASS"
        code = 0

    print(f"\nVEREDICTO FINAL: {verdict}")
    return code


if __name__ == "__main__":
    sys.exit(main())
