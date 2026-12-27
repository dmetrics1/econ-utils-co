"""Pobreza monetaria, desigualdad y pobreza multidimensional.

- **Pobreza monetaria**: familia Foster-Greer-Thorbecke (FGT). Es pobre quien
  tiene un ingreso *inferior* a la línea, como en la definición del DANE.
- **Desigualdad**: coeficiente de Gini ponderado.
- **IPM**: método de Alkire y Foster con los pesos y el umbral de Colombia.

Unidades, como en los boletines del DANE: la incidencia, la brecha y la severidad
van en porcentaje; el Gini y la incidencia ajustada, entre 0 y 1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, misma_forma, pesos_validos

__all__ = [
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
]


def fgt(ingreso: Any, linea: Any, fex: Any, alpha: float) -> float:
    """Índice de Foster-Greer-Thorbecke, en porcentaje.

    ``100 × Σ w · ((z − y) / z)^α · [y < z] / Σ w``

    Parameters
    ----------
    ingreso : array-like
        Ingreso per cápita de la unidad de gasto, una fila por persona.
    linea : float o array-like
        Línea de pobreza. Puede ser un array con la línea de cada persona, porque
        el DANE usa valores distintos por ciudad y zona.
    fex : array-like
        Factor de expansión de personas.
    alpha : float
        0 = incidencia, 1 = brecha, 2 = severidad.

    Examples
    --------
    >>> fgt([50, 200], 100, [1, 1], alpha=1)
    25.0
    """
    if not alpha >= 0:
        raise ValueError(f"`alpha` debe ser mayor o igual a 0, se recibió {alpha}")
    y, w = a_float(ingreso, "ingreso"), a_float(fex, "fex")
    z = a_float(linea, "linea")
    if z.ndim == 0:
        z = np.full(y.shape, float(z))
    misma_forma(ingreso=y, linea=z, fex=w)
    if (z <= 0).any():
        raise ValueError("`linea` debe ser mayor que 0")
    ok = np.isfinite(y) & np.isfinite(z) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    y, z, w = y[ok], z[ok], w[ok]
    pobre = y < z
    aporte = np.zeros(y.shape)
    aporte[pobre] = ((z[pobre] - y[pobre]) / z[pobre]) ** alpha
    return float(np.sum(w * aporte) / np.sum(w) * 100.0)


def incidencia_pobreza(ingreso: Any, linea: Any, fex: Any) -> float:
    """Porcentaje de personas con ingreso inferior a la línea (FGT con α = 0).

    Examples
    --------
    >>> incidencia_pobreza([50, 100, 200], 100, [1, 1, 2])
    25.0
    """
    return fgt(ingreso, linea, fex, 0)


def brecha_pobreza(ingreso: Any, linea: Any, fex: Any) -> float:
    """Brecha de pobreza (FGT con α = 1), en porcentaje."""
    return fgt(ingreso, linea, fex, 1)


def severidad_pobreza(ingreso: Any, linea: Any, fex: Any) -> float:
    """Severidad de la pobreza (FGT con α = 2), en porcentaje."""
    return fgt(ingreso, linea, fex, 2)


def gini(ingreso: Any, fex: Any) -> float:
    """Coeficiente de Gini ponderado, entre 0 (igualdad) y 1.

    Es el área de la curva de Lorenz ponderada, sin corrección por tamaño de
    muestra: no cambia si se reescalan los pesos. (``svygini``, del paquete
    ``convey`` de R, usa una fórmula que sí depende de esa escala, así que puede
    diferir un poco en muestras pequeñas.) Devuelve ``nan`` si no hay datos o el
    ingreso total es 0.

    Examples
    --------
    >>> gini([1, 1, 1], [10, 20, 30])
    0.0
    >>> gini([0, 1], [3, 1])
    0.75
    """
    y, w = a_float(ingreso, "ingreso"), a_float(fex, "fex")
    misma_forma(ingreso=y, fex=w)
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
    y, w = y[ok], w[ok]
    if (y < 0).any():
        raise ValueError("El Gini no está definido con ingresos negativos")
    total = float(np.sum(w * y))
    if total == 0:
        return float("nan")
    orden = np.argsort(y)
    y, w = y[orden], w[orden]
    # Rango medio de cada persona en la población: tolera empates sin tratarlos aparte.
    rango = np.cumsum(w) - w / 2
    g = 2 * float(np.sum(w * y * rango)) / (float(w.sum()) * total) - 1
    return max(g, 0.0) if g > -1e-12 else g


#: Pesos de los 15 indicadores del IPM de Colombia: cada una de las 5 dimensiones
#: pesa 0,2 y se reparte por igual entre sus indicadores.
PESOS_IPM: Mapping[str, float] = MappingProxyType({
    # Condiciones educativas del hogar
    "logro_educativo": 0.1,
    "analfabetismo": 0.1,
    # Condiciones de la niñez y la juventud
    "inasistencia_escolar": 0.05,
    "rezago_escolar": 0.05,
    "atencion_integral": 0.05,
    "trabajo_infantil": 0.05,
    # Trabajo
    "desempleo_larga_duracion": 0.1,
    "empleo_formal": 0.1,
    # Salud
    "aseguramiento_salud": 0.1,
    "barreras_acceso_salud": 0.1,
    # Vivienda y servicios públicos
    "acueducto": 0.04,
    "alcantarillado": 0.04,
    "pisos": 0.04,
    "paredes": 0.04,
    "hacinamiento": 0.04,
})

#: Un hogar es pobre si su puntaje es mayor o igual a 5/15.
UMBRAL_IPM: float = 5 / 15


@dataclass(frozen=True)
class ResultadoIPM:
    """Medidas de Alkire y Foster.

    Attributes
    ----------
    incidencia : float
        H, porcentaje de personas pobres.
    intensidad : float
        A, porcentaje promedio de privaciones entre los pobres.
    incidencia_ajustada : float
        M0 = H × A, entre 0 y 1. Es el "índice" que publica el DANE.
    contribuciones : dict
        Aporte porcentual de cada indicador a M0; suman 100.
    """

    incidencia: float
    intensidad: float
    incidencia_ajustada: float
    contribuciones: dict[str, float]


def _matriz(privaciones: Any, pesos: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Matriz de privaciones (filas × indicadores) y vector de pesos, ya validados."""
    p = np.array(list(pesos.values()), dtype=float)
    if not ((p >= 0).all() and np.isclose(p.sum(), 1.0)):
        raise ValueError(f"Los pesos deben ser no negativos y sumar 1; suman {p.sum()}")
    disponibles = set(privaciones.columns if hasattr(privaciones, "columns") else privaciones)
    faltan = [n for n in pesos if n not in disponibles]
    if faltan:
        raise KeyError(f"Faltan indicadores de privación: {', '.join(faltan)}")
    columnas = {n: a_float(privaciones[n], n) for n in pesos}
    misma_forma(**columnas)
    for n, col in columnas.items():
        if not np.isin(col, (0.0, 1.0)).all():
            raise ValueError(f"`{n}` solo admite 0 o 1, sin faltantes")
    return np.column_stack(list(columnas.values())), p


def puntaje_privaciones(
    privaciones: Any, pesos: Mapping[str, float] = PESOS_IPM
) -> np.ndarray:
    """Puntaje de cada fila: suma ponderada de sus privaciones, entre 0 y 1."""
    g, p = _matriz(privaciones, pesos)
    return np.asarray(g @ p)


def pobreza_multidimensional(
    privaciones: Any,
    fex: Any,
    *,
    pesos: Mapping[str, float] = PESOS_IPM,
    umbral: float = UMBRAL_IPM,
) -> ResultadoIPM:
    """Índice de pobreza multidimensional por el método de Alkire y Foster.

    Parameters
    ----------
    privaciones : DataFrame o dict de columnas
        Indicadores 0/1 (1 = privación) con los nombres de ``pesos``. La privación
        se define en el hogar y se asigna a todos sus integrantes.
    fex : array-like
        Factor de expansión. Para la incidencia oficial, el de personas.
    pesos, umbral
        Por defecto, los del IPM de Colombia.

    Examples
    --------
    >>> r = pobreza_multidimensional(
    ...     {"educacion": [1, 1, 0], "salud": [1, 0, 0]}, fex=[1, 1, 2],
    ...     pesos={"educacion": 0.5, "salud": 0.5}, umbral=0.5,
    ... )
    >>> r.incidencia, r.intensidad, r.incidencia_ajustada
    (50.0, 75.0, 0.375)
    """
    if not 0 < umbral <= 1:
        raise ValueError(f"`umbral` debe estar entre 0 y 1, se recibió {umbral}")
    g, p = _matriz(privaciones, pesos)
    w = a_float(fex, "fex")
    if w.shape != (len(g),):
        raise ValueError(f"`fex` debe tener {len(g)} valores, tiene forma {w.shape}")
    w = pesos_validos(w)
    poblacion = float(w.sum())
    puntaje = g @ p
    # Holgura para que un puntaje igual al umbral no se pierda por redondeo binario.
    pobre = puntaje >= umbral - 1e-9
    n_pobres = float(w[pobre].sum())
    if poblacion == 0:
        nan = float("nan")
        return ResultadoIPM(nan, nan, nan, dict.fromkeys(pesos, nan))
    aportes = (w[pobre] @ g[pobre]) * p / poblacion
    m0 = float(aportes.sum())
    return ResultadoIPM(
        incidencia=n_pobres / poblacion * 100.0,
        intensidad=m0 * poblacion / n_pobres * 100.0 if n_pobres else float("nan"),
        incidencia_ajustada=m0,
        contribuciones={
            n: float(a) / m0 * 100.0 if m0 else float("nan")
            for n, a in zip(pesos, aportes, strict=True)
        },
    )
