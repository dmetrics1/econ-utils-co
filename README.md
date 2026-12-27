# econ-utils-co

### Indicadores oficiales a partir de los microdatos del DANE, con su margen de error.

[![Python](https://img.shields.io/badge/python-3.10+-2563EB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://img.shields.io/github/actions/workflow/status/dmetrics1/econ-utils-co/ci.yml?style=flat-square&label=tests&color=10B981)](https://github.com/dmetrics1/econ-utils-co/actions)
[![License](https://img.shields.io/github/license/dmetrics1/econ-utils-co?style=flat-square&color=06B6D4)](https://github.com/dmetrics1/econ-utils-co/blob/main/LICENSE)

Paquete liviano (solo depende de **NumPy**) para analizar la GEIH, la ECV y otras encuestas de Colombia:

- **Estadística ponderada** por el factor de expansión: totales, medias, cuantiles y dispersión.
- **Precisión** con diseño muestral complejo: error estándar, coeficiente de variación e intervalos.
- **Mercado laboral**: TGP, TO, TD, subocupación y subutilización, según la metodología de la GEIH.
- **Informalidad**: la regla oficial del DANE, aplicada persona por persona.
- **Pobreza y desigualdad**: incidencia, brecha, severidad, Gini e IPM.

Acepta listas, arrays de NumPy y columnas de pandas o Polars. Nació de generalizar el código de varios proyectos con microdatos del DANE, para no reescribirlo en cada repositorio.

## 📦 Instalación

```bash
pip install econ-utils-co
```

## 🚀 Uso

### Una encuesta, todos sus indicadores

```python
import econ_utils_co as eu

enc = eu.Encuesta.geih(df)              # base anual con los módulos unidos

enc.indicador("td")                     # valor, error estándar, CV e intervalo
enc.indicador("td", por="DPTO")         # una tabla: .a_pandas() o .a_polars()
enc.indicador("informalidad", por=["PER", "P3271"], donde="13 ciudades")

c = enc.comparar("td", "PER", 2024, 2025)
c.diferencia, c.intervalo, c.significativa   # ¿el cambio es estadísticamente significativo?
```

`Encuesta.geih` ya sabe cuáles son el factor, los estratos, los meses y las 13 y 23 ciudades. Los indicadores son `poblacion`, `pet`, `ft`, `ocupados`, `desocupados`, `fuera_ft`, `informales`, `tgp`, `to`, `td` e `informalidad`; las poblaciones salen como promedio mensual. Con cualquier variable suya use `enc.total`, `enc.media`, `enc.proporcion` o `enc.razon`.

Para otra encuesta, indique sus columnas:

```python
>>> import econ_utils_co as eu
>>> datos = {"region": ["Caribe", "Caribe", "Andina", "Andina"],
...          "gasto": [10, 20, 30, 50], "peso": [1, 3, 2, 2], "upm": [1, 2, 3, 4]}
>>> enc = eu.Encuesta(datos, fex="peso", conglomerados="upm")
>>> enc.media("gasto", por="region").a_dict()["valor"]
[40.0, 17.5]

```

### Estadística ponderada

```python
>>> import econ_utils_co as eu
>>> ingresos = [800_000, 1_200_000, 2_500_000, 900_000]
>>> fex = [120, 340, 15, 500]
>>> eu.mediana_ponderada(ingresos, fex)
900000.0
>>> eu.cuantil_ponderado(ingresos, fex, 0.9)
1200000.0

```

### Mercado laboral desde los microdatos

```python
>>> geih = {
...     "OCI":     [1,    1,    None, None, None],
...     "DSI":     [None, None, 1,    None, None],
...     "P6040":   [35,   52,   24,   70,   9],
...     "FEX_C18": [600,  300,  100,  500,  400],
... }
>>> r = eu.resumen_mercado_laboral(geih["OCI"], geih["DSI"], geih["P6040"], geih["FEX_C18"])
>>> r.td, r.to, round(r.tgp, 1)
(10.0, 60.0, 66.7)

```

Con varios meses apilados, use `periodos` (12 para un año): la suma de factores de 12 meses es 12 veces la población. Las tasas también se calculan desde agregados, incluso con columnas de pandas:

```python
>>> eu.tasa_desempleo(desocupados=10, pea=100)   # alias: eu.td
10.0

```

### Una tasa con su margen de error

```python
>>> desocupado = [1, 0, 0, 1, 0, 0, 0, 1]
>>> fuerza     = [1, 1, 1, 1, 1, 1, 1, 1]
>>> pesos      = [50, 80, 60, 40, 90, 70, 30, 60]
>>> vivienda   = [1, 1, 2, 2, 3, 3, 4, 4]
>>> estrato    = [1, 1, 1, 1, 2, 2, 2, 2]
>>> e = eu.estimar_razon(desocupado, fuerza, pesos, estratos=estrato,
...                      conglomerados=vivienda, escala=100)
>>> round(e.valor, 1), round(e.error_estandar, 1), e.calidad
(31.2, 17.1, 'poco confiable')

```

Para una subpoblación use `dominio=` en lugar de filtrar las filas; si filtra, el error queda mal calculado.

> **Ojo con la GEIH:** los microdatos públicos no traen los segmentos de muestreo, así que el error es una aproximación. `Encuesta.geih` usa departamento × clase por mes como estratos y la vivienda como conglomerado; abajo está qué tan cerca queda del que publica el DANE.

### Informalidad

```python
ei = eu.clasificar_formalidad(geih)            # 1 formal, 0 informal, nan no ocupado
eu.proporcion_ponderada(1 - ei, geih["FEX_C18"])  # % de ocupados informales
```

Necesita las columnas de `eu.VARIABLES_INFORMALIDAD`.

### Pobreza, desigualdad e IPM

```python
>>> ingreso_pc, fexp = [150_000, 400_000, 900_000, 3_000_000], [10, 20, 40, 30]
>>> eu.incidencia_pobreza(ingreso_pc, 480_000, fexp)   # la línea puede variar por persona
30.0
>>> round(eu.gini(ingreso_pc, fexp), 3)
0.42

```

`eu.pobreza_multidimensional(privaciones, fexp)` recibe los 15 indicadores 0/1 del IPM y devuelve la incidencia, la intensidad, la incidencia ajustada y la contribución de cada indicador.

## 📚 API

| Módulo | Funciones |
|---|---|
| `encuesta` | `Encuesta` (`geih`, `indicador`, `comparar`, `total`, `media`, `proporcion`, `razon`), `Tabla`, `CIUDADES_13`, `CIUDADES_23` |
| `ponderacion` | `total_ponderado`, `media_ponderada`, `proporcion_ponderada`, `mediana_ponderada`, `cuantil_ponderado`, `varianza_ponderada`, `desviacion_ponderada` |
| `precision` | `estimar_total`, `estimar_media`, `estimar_proporcion`, `estimar_razon`, `comparar`, `clasificar_cv`, `Estimacion`, `Comparacion` |
| `mercado_laboral` | `resumen_mercado_laboral` y las tasas de abajo |
| `informalidad` | `clasificar_formalidad`, `VARIABLES_INFORMALIDAD` |
| `pobreza` | `incidencia_pobreza`, `brecha_pobreza`, `severidad_pobreza`, `fgt`, `gini`, `puntaje_privaciones`, `pobreza_multidimensional`, `PESOS_IPM`, `UMBRAL_IPM` |

Todo se importa desde `econ_utils_co`, y cada función trae su documentación (`help(eu.gini)`).

| Tasa | Fórmula (× 100) |
|---|---|
| `tasa_global_participacion` · `tgp` | FT / PET |
| `tasa_ocupacion` · `to` | Ocupados / PET |
| `tasa_desempleo` · `td` | Desocupados / FT |
| `tasa_bruta_participacion` | FT / PT |
| `porcentaje_pet` | PET / PT |
| `tasa_subocupacion` | Subocupados / FT |
| `tasa_informalidad` | Informales / Ocupados |
| `tasa_combinada_subocupacion_desempleo` | (SIH + Desocupados) / FT |
| `tasa_combinada_desempleo_ftp` | (Desocupados + FTP) / (FT + FTP) |
| `medida_compuesta_subutilizacion` | (SIH + Desocupados + FTP) / (FT + FTP) |

> **PT** población total · **PET** población en edad de trabajar (15 años y más) · **FT** fuerza de trabajo, antes PEA (ocupados + desocupados) · **FTP** fuerza de trabajo potencial · **SIH** subocupados por insuficiencia de horas.

## ✅ Validación

Con microdatos reales de la GEIH, contra los anexos estadísticos del DANE:

| Qué | Periodos | Resultado |
|---|---|---|
| Poblaciones, TGP, TO y TD, nacional y 13 ciudades | 12 meses de 2024 | Iguales |
| Ocupados, desocupados, fuera de la fuerza de trabajo y tasas, también por cabeceras y rural | Agosto y junio-agosto de 2026 | Iguales |
| Informalidad: nacional, 13 y 23 ciudades, y 14 ciudades | 10 trimestres móviles de 2024 | Igual |
| Error estándar | Diciembre y último trimestre de 2024 | Entre 0,90 y 1,10 veces el del DANE |
| Error estándar | Agosto y junio-agosto de 2026 | Entre 0,86 y 1,19 veces el del DANE |
| Si el cambio anual es significativo | 2023-2024 y 2025-2026 | 67 de 72 conclusiones iguales; las otras cinco, con p entre 0,03 y 0,07 |

No se ha contrastado el error estándar por departamento, por ciudad ni el de la informalidad. En el último trimestre de 2024, cabeceras y rural difieren del anexo en hasta 0,003 %. Con sus propias bases puede repetir las filas del error y la significancia: `python scripts/validar_geih.py`.

Con datos sintéticos, en cada cambio del código:

| Qué | Contra qué |
|---|---|
| Diferencia entre grupos y totales con base conocida | Paquete `survey` de R (`svycontrast`, `svyratio`) |
| Totales, medias y razones, con su error estándar | Paquete `survey` de R, en una muestra estratificada por conglomerados ([script](https://github.com/dmetrics1/econ-utils-co/blob/main/tests/datos/referencia_survey.R)) |
| Cuantiles | `svyquantile` de R, con `qrule = "math"` |
| Informalidad | La traducción de [informalidad-colombia](https://github.com/dmetrics1/informalidad-colombia), que reproduce el anexo estadístico del DANE de 2022 a 2026 |
| Gini | Su definición: la diferencia media entre todos los pares de personas |

## 📖 Fuentes

- DANE. *Metodología general de la Gran Encuesta Integrada de Hogares*, DSO-GEIH-MET-001, V11 (2023).
- DANE. Anexo estadístico *Ocupación informal y seguridad social*, hoja `Código_STATA`.
- DANE. *Metodología del Índice de Pobreza Multidimensional*; Angulo, Díaz y Pardo (2011), *Archivos de Economía* 382, DNP.
- Foster, Greer y Thorbecke (1984). A class of decomposable poverty measures. *Econometrica*, 52(3).
- Alkire y Foster (2011). Counting and multidimensional poverty measurement. *Journal of Public Economics*, 95(7-8).

Este paquete no es un producto oficial del DANE.

## 🧪 Desarrollo

```bash
git clone https://github.com/dmetrics1/econ-utils-co.git
cd econ-utils-co
pip install -e ".[dev]"
pytest          # tests y ejemplos de la documentación
ruff check .
mypy
```

Los cambios de cada versión están en el [CHANGELOG](https://github.com/dmetrics1/econ-utils-co/blob/main/CHANGELOG.md). Versión en R: [econUtilsCo](https://github.com/dmetrics1/econUtilsCo).

## 📄 Licencia

MIT — ver [`LICENSE`](https://github.com/dmetrics1/econ-utils-co/blob/main/LICENSE).

## 👤 Autor

**Daniel Molina Barrios** — Economista & Data Scientist · Santa Marta, Colombia

[![GitHub](https://img.shields.io/badge/GitHub-2563EB?style=flat-square&logo=github&logoColor=white)](https://github.com/dmetrics1)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-7C3AED?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/danieljmolina/)
