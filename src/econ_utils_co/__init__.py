"""econ-utils-co — utilidades de econometría aplicada para microdatos del DANE.

Estadística ponderada por factor de expansión e indicadores del mercado
laboral (TD, TO, TGP) según la metodología oficial DANE / OIT.
"""

from __future__ import annotations

from econ_utils_co.mercado_laboral import (
    tasa_desempleo,
    tasa_global_participacion,
    tasa_ocupacion,
    td,
    tgp,
    to,
)
from econ_utils_co.ponderacion import (
    cuantil_ponderado,
    media_ponderada,
    mediana_ponderada,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # ponderación
    "cuantil_ponderado",
    "mediana_ponderada",
    "media_ponderada",
    # mercado laboral
    "tasa_desempleo",
    "tasa_ocupacion",
    "tasa_global_participacion",
    "td",
    "to",
    "tgp",
]
