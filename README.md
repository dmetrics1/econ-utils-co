# econ-utils-co

### Utilidades de econometría aplicada para microdatos del DANE — estadística ponderada e indicadores del mercado laboral.

[![PyPI](https://img.shields.io/badge/PyPI-econ--utils--co-7C3AED?style=flat-square&logo=pypi&logoColor=white)](https://pypi.org/project/econ-utils-co/)
[![Python](https://img.shields.io/badge/python-3.9+-2563EB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://img.shields.io/github/actions/workflow/status/dmetrics1/econ-utils-co/ci.yml?style=flat-square&label=tests&color=10B981)](https://github.com/dmetrics1/econ-utils-co/actions)
[![License](https://img.shields.io/github/license/dmetrics1/econ-utils-co?style=flat-square&color=06B6D4)](LICENSE)

Paquete liviano (solo depende de **NumPy**) con la lógica que se repite en todo análisis de microdatos de encuestas colombianas: **estimaciones ponderadas por el factor de expansión (FEX)** e **indicadores del mercado laboral** según la metodología oficial DANE / OIT.

Nació de extraer y generalizar el código —ya probado— de varios proyectos de mercado laboral y pobreza (GEIH, EMICRON, IPM), para no reescribir las mismas funciones en cada repositorio.

## 📦 Instalación

```bash
pip install git+https://github.com/dmetrics1/econ-utils-co
```

## 🚀 Uso

```python
import econ_utils_co as eu

# --- Estadística ponderada por factor de expansión ---
ingresos = [800_000, 1_200_000, 2_500_000, 900_000]
fex      = [120,      340,        15,        500]

eu.mediana_ponderada(ingresos, fex)   # mediana de ingresos expandida
eu.media_ponderada(ingresos, fex)     # promedio ponderado
eu.cuantil_ponderado(ingresos, fex, 0.9)  # percentil 90

# --- Indicadores del mercado laboral (DANE/OIT) ---
eu.tasa_desempleo(desocupados=10, pea=100)       # TD = 10.0
eu.tasa_ocupacion(ocupados=90, pet=200)          # TO = 45.0
eu.tasa_global_participacion(pea=100, pet=200)   # TGP = 50.0

# Alias cortos
eu.td(10, 100)   # 10.0
eu.to(90, 200)   # 45.0
eu.tgp(100, 200) # 50.0
```

## 📚 API

### `econ_utils_co.ponderacion`
| Función | Descripción |
|---|---|
| `cuantil_ponderado(values, weights, q)` | Cuantil `q` (0–1) ponderado por acumulación de pesos |
| `mediana_ponderada(values, weights)` | Mediana ponderada (cuantil 0.5) |
| `media_ponderada(values, weights)` | Promedio ponderado `Σ(v·w) / Σw` |

Todas descartan valores no finitos y pesos ≤ 0, y devuelven `nan` si no quedan observaciones válidas.

### `econ_utils_co.mercado_laboral`
| Función | Fórmula |
|---|---|
| `tasa_desempleo(desocupados, pea)` · `td` | Desocupados / PEA × 100 |
| `tasa_ocupacion(ocupados, pet)` · `to` | Ocupados / PET × 100 |
| `tasa_global_participacion(pea, pet)` · `tgp` | PEA / PET × 100 |

> **PET** = Población en Edad de Trabajar · **PEA** = Población Económicamente Activa (ocupados + desocupados).

## 🧪 Desarrollo

```bash
git clone https://github.com/dmetrics1/econ-utils-co.git
cd econ-utils-co
pip install -e ".[dev]"
pytest          # 17 tests
ruff check .
```

## 📄 Licencia

MIT — ver [`LICENSE`](LICENSE).

## 👤 Autor

**Daniel Molina Barrios** — Economista & Data Scientist · Santa Marta, Colombia

[![GitHub](https://img.shields.io/badge/GitHub-2563EB?style=flat-square&logo=github&logoColor=white)](https://github.com/dmetrics1)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-7C3AED?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/danieljmolina/)
