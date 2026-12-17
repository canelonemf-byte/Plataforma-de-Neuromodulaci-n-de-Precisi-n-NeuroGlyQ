# Plataforma de Neuromodulación de Precisión NeuroGlyQ

Repositorio técnico del ecosistema multiescala **NeuroGlyQ** (Bloques A–D), estructurado bajo auditoría de unidades del Sistema Internacional (SI) y niveles de evidencia científica (`HECHO`, `MODELO`, `HIPOTESIS`, `NO_CONFIRMADO`).

## Estructura del proyecto

```text
neuroglyq/
├── data/
│   └── parametros_simbolicos.csv          # 32 variables en unidades SI y estado de evidencia
├── src/
│   ├── quantum_core/
│   │   └── zpe_kie_model.py               # Modelo ZPE y Efecto Isotópico Cinético (D2-Gly)
│   ├── chem_bio_meta/
│   │   └── rayleigh_plesset_meta.py       # Dinámica de cavitación estable y límites MI
│   ├── algorithms/
│   │   └── maestro_multiescala.py         # Algoritmo Maestro Multiescala y control MPC
│   └── bots/
│       └── repo_auditor.py                # Auditor pre-commit (SI, evidencia, LaTeX, SHA-256)
├── tests/
│   ├── test_dimensional_and_io.py         # Pruebas de esquema CSV y coherencia dimensional
│   └── test_simuladores_neuroglyq.py      # Pruebas unitarias de los simuladores físicos
└── .gitignore
```

## Verificación rápida en local (Python 3 estándar)

No requiere librerías externas ni hardware cuántico (ejecución clásica verificada):

```bash
# 1. Auditoría de unidades SI, evidencia y limpieza de archivos
python3 -B src/bots/repo_auditor.py --csv data/parametros_simbolicos.csv --root .

# 2. Pruebas de esquema y coherencia dimensional
python3 -B tests/test_dimensional_and_io.py

# 3. Pruebas de los simuladores ZPE/KIE, Rayleigh-Plesset y Algoritmo Maestro
python3 -B tests/test_simuladores_neuroglyq.py

# 4. Ejecución directa del Algoritmo Maestro Multiescala
python3 -B -m src.algorithms.maestro_multiescala
```
