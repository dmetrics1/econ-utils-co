"""econ-utils-co: utilidades de econometría aplicada para microdatos del DANE.

Estadística ponderada por factor de expansión, precisión con diseño muestral
complejo, mercado laboral, informalidad, pobreza y desigualdad, con las
definiciones oficiales del DANE.
"""

from __future__ import annotations

from econ_utils_co.encuesta import CIUDADES_13, CIUDADES_23, Encuesta, Tabla
from econ_utils_co.informalidad import (
    VARIABLES_INFORMALIDAD,
    clasificar_formalidad,
)
from econ_utils_co.mercado_laboral import (
    ResumenLaboral,
    medida_compuesta_subutilizacion,
    porcentaje_pet,
    resumen_mercado_laboral,
    tasa_bruta_participacion,
    tasa_combinada_desempleo_ftp,
    tasa_combinada_subocupacion_desempleo,
    tasa_desempleo,
    tasa_global_participacion,
    tasa_informalidad,
    tasa_ocupacion,
    tasa_subocupacion,
    td,
    tgp,
    to,
)
from econ_utils_co.pobreza import (
    PESOS_IPM,
    UMBRAL_IPM,
    ResultadoIPM,
    brecha_pobreza,
    fgt,
    gini,
    incidencia_pobreza,
    pobreza_multidimensional,
    puntaje_privaciones,
    severidad_pobreza,
)
from econ_utils_co.ponderacion import (
    cuantil_ponderado,
    desviacion_ponderada,
    media_ponderada,
    mediana_ponderada,
    proporcion_ponderada,
    total_ponderado,
    varianza_ponderada,
)
from econ_utils_co.precision import (
    Comparacion,
    Estimacion,
    clasificar_cv,
    comparar,
    estimar_media,
    estimar_proporcion,
    estimar_razon,
    estimar_total,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    # encuesta
    "Encuesta",
    "Tabla",
    "CIUDADES_13",
    "CIUDADES_23",
    # informalidad
    "VARIABLES_INFORMALIDAD",
    "clasificar_formalidad",
    # mercado_laboral
    "tasa_desempleo",
    "tasa_ocupacion",
    "tasa_global_participacion",
    "tasa_bruta_participacion",
    "porcentaje_pet",
    "tasa_subocupacion",
    "tasa_informalidad",
    "tasa_combinada_subocupacion_desempleo",
    "tasa_combinada_desempleo_ftp",
    "medida_compuesta_subutilizacion",
    "td",
    "to",
    "tgp",
    "ResumenLaboral",
    "resumen_mercado_laboral",
    # pobreza
    "fgt",
    "incidencia_pobreza",
    "brecha_pobreza",
    "severidad_pobreza",
    "gini",
    "PESOS_IPM",
    "UMBRAL_IPM",
    "ResultadoIPM",
    "puntaje_privaciones",
    "pobreza_multidimensional",
    # ponderacion
    "cuantil_ponderado",
    "mediana_ponderada",
    "media_ponderada",
    "total_ponderado",
    "proporcion_ponderada",
    "varianza_ponderada",
    "desviacion_ponderada",
    # precision
    "Comparacion",
    "Estimacion",
    "comparar",
    "clasificar_cv",
    "estimar_total",
    "estimar_media",
    "estimar_proporcion",
    "estimar_razon",
]
