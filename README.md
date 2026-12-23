# Plataforma de Neuromodulación de Precisión NeuroGlyQ

Repositorio técnico del ecosistema multiescala **NeuroGlyQ** (Bloques A–D), estructurado bajo auditoría de unidades del Sistema Internacional (SI) y niveles de evidencia científica (`HECHO`, `MODELO`, `HIPOTESIS`, `NO_CONFIRMADO`).

## Estructura del proyecto

```text
neuroglyq/
├── .github/
│   └── workflows/
│       └── ci.yml                         # Flujo CI automático (pytest + auditoría + maestro)
├── data/
│   └── parametros_simbolicos.csv          # 32 variables en unidades SI y estado de evidencia
├── docs/
│   └── figures/
│       ├── cavitacion_rayleigh_plesset.png
│       └── efecto_isotopico_cinetico_kie.png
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
├── pytest.ini
└── .gitignore
```

## Ecuaciones y simulaciones del modelo (`[MODELO]`)

### 1. Energía de Punto Cero (ZPE) y Efecto Isotópico Cinético (KIE)

La sustitución de hidrógeno por deuterio en la glicina (`D2-Gly`) reduce la frecuencia vibracional de estiramiento ($\tilde{\nu}_{\text{C-H}} \approx 2900\text{ cm}^{-1}$ a $\tilde{\nu}_{\text{C-D}} \approx 2100\text{ cm}^{-1}$, datos `[HECHO]`), disminuyendo la Energía de Punto Cero:

$$E_{\text{ZPE}} = \frac{1}{2} h c \tilde{\nu}, \qquad \text{KIE} = \frac{k_H}{k_D} \approx \exp\!\left(\frac{\Delta E_{\text{ZPE}}}{k_B T}\right)$$

A temperatura corporal ($T = 310.15\text{ K}$ / $37\text{ °C}$), el modelo arroja $\Delta E_{\text{ZPE}} = 4.79\text{ kJ/mol}$ y un **$\text{KIE} = 6.40$**, dentro de la banda esperada de laboratorio ($3.0\text{–}7.0$).

![Curva del Efecto Isotópico Cinético (KIE) para D2-Gly](docs/figures/efecto_isotopico_cinetico_kie.png)

* **Interpretación técnica:** La barrera energética adicional del enlace $\text{C-D}$ ralentiza la degradación enzimática en un factor cercano a $6.4\times$ respecto a la glicina natural, extendiendo la ventana terapéutica simulada en plasma (`[MODELO]`).

---

### 2. Dinámica de cavitación estable (Rayleigh-Plesset con cubierta lipídica)

La respuesta radial $R(t)$ de la microburbuja ($R_0 = 1.5\ \mu\text{m}$) bajo excitación acústica $P_{\text{ac}}(t) = -P_- \sin(2\pi f t)$ se modela en unidades SI incluyendo la elasticidad ($\chi$) y viscosidad superficial ($\kappa_s$) de la monocapa fosfolipídica (DSPC/DSPE-PEG2000):

$$\rho \left( R\ddot{R} + \frac{3}{2}\dot{R}^2 \right) = \left(P_0 + \frac{2\sigma}{R_0}\right)\left(\frac{R_0}{R}\right)^{3\gamma} - \frac{2\sigma}{R} - \frac{2\chi}{R}\left(\frac{R}{R_0} - 1\right) - \left(\frac{4\mu}{R} + \frac{4\kappa_s}{R^2}\right)\dot{R} - \left(P_0 + P_{\text{ac}}(t)\right)$$

![Dinámica de cavitación estable Rayleigh-Plesset](docs/figures/cavitacion_rayleigh_plesset.png)

* **Interpretación técnica:** A presión nominal ($P_- = 0.30\text{ MPa}$), tanto el régimen **cortical ($650\text{ kHz}$)** como el **profundo ($220\text{ kHz}$)** permanecen en cavitación estable ($R_{\max}/R_0 = 1.416$ con $\text{MI} = 0.372$ en cortical; $R_{\max}/R_0 = 1.397$ con $\text{MI} = 0.640$ en profundo), un $\sim 30\%$ por debajo del umbral de cavitación inercial ($R_{\max}/R_0 = 2.0$).

> **Nota de rigor científico:** Los resultados numéricos y gráficas corresponden al nivel **`[MODELO]`** basado en constantes físicas y parámetros de diseño. Los parámetros locales en tejido vivo (`constante_cinetica_local`, `temperatura_local_tejido`) y la eficacia clínica en humanos (`eficacia_clinica_humana`) permanecen clasificados como **`[NO_CONFIRMADO]`** / **`[HIPOTESIS]`** hasta completar la validación experimental y clínica (2028–2031).

## Verificación rápida en local (Python 3 estándar)

No requiere librerías externas ni hardware cuántico (ejecución clásica verificada):

```bash
# 1. Auditoría de unidades SI, evidencia y limpieza de archivos
python3 -B src/bots/repo_auditor.py --csv data/parametros_simbolicos.csv --root .

# 2. Pruebas de esquema y coherencia dimensional
python3 -B tests/test_dimensional_and_io.py

# 3. Pruebas de los simuladores ZPE/KIE, Rayleigh-Plesset y Algoritmo Maestro
python3 -B tests/test_simuladores_neuroglyq.py

# 4. Ejecución conjunta con pytest (opcional, si está instalado)
python3 -B -m pytest tests/test_dimensional_and_io.py tests/test_simuladores_neuroglyq.py -v -p no:cacheprovider

# 5. Ejecución directa del Algoritmo Maestro Multiescala
python3 -B -m src.algorithms.maestro_multiescala
```

## Autoría

Lázaro López Paz, El Prat de Llobregat, Barcelona, España, con asistencia de IA (ORCID: [0000-0001-8601-1963](https://orcid.org/0000-0001-8601-1963)).
