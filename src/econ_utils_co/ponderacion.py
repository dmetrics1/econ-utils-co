"""Estadística ponderada por factores de expansión.

Funciones puras (NumPy) para estimar totales, medias, dispersión y cuantiles con
pesos muestrales: el factor de expansión (FEX) de las encuestas del DANE y, en
general, el de cualquier muestra con diseño complejo.

Todas descartan los valores no finitos y los pesos no finitos o menores o
iguales a 0. Son estimaciones puntuales; para el error estándar, el coeficiente
de variación y los intervalos, ver :mod:`econ_utils_co.precision`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, misma_forma

__all__ = [
    "cuantil_ponderado",
    "mediana_ponderada",
    "media_ponderada",
    "total_ponderado",
    "proporcion_ponderada",
    "varianza_ponderada",
    "desviacion_ponderada",
]

ArrayLike = Sequence[float] | np.ndarray | Any

# Holgura relativa al comparar pesos acumulados: 0.1 + 0.2 no es exactamente 0.3.
_TOL = 1e-12


def _limpiar(values: ArrayLike, weights: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convierte a array y descarta valores/pesos no finitos o con peso <= 0."""
    v = a_float(values, "values")
    w = a_float(weights, "weights")
    misma_forma(values=v, weights=w)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return v[mask], w[mask]


def cuantil_ponderado(values: ArrayLike, weights: ArrayLike, q: float) -> float:
    """Cuantil ponderado por acumulación de pesos.

    Es el menor valor cuya distribución acumulada ponderada alcanza ``q`` (la
    inversa de la función de distribución, tipo 1 de Hyndman y Fan): siempre
    devuelve un valor observado, sin interpolar.

    Parameters
    ----------
    values : array-like
        Valores de la variable (p. ej., ingresos).
    weights : array-like
        Pesos muestrales (factor de expansión). Misma forma que ``values``.
    q : float
        Cuantil deseado en el intervalo [0, 1] (0.5 = mediana).

    Returns
    -------
    float
        El cuantil ponderado, o ``nan`` si no hay observaciones válidas.

    Examples
    --------
    >>> cuantil_ponderado([1, 2, 3, 4, 5], [1, 1, 1, 1, 1], 0.5)
    3.0
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"`q` debe estar entre 0 y 1, se recibió {q}")
    v, w = _limpiar(values, weights)
    if len(v) == 0:
        return float("nan")
    idx = np.argsort(v)
    w_cum = np.cumsum(w[idx])
    corte = w_cum[-1] * q * (1 - _TOL)
    return float(v[idx][np.searchsorted(w_cum, corte, side="left")])


def mediana_ponderada(values: ArrayLike, weights: ArrayLike) -> float:
    """Mediana ponderada (cuantil 0.5).

    Examples
    --------
    >>> mediana_ponderada([1, 10], [1, 1000])
    10.0
    """
    return cuantil_ponderado(values, weights, 0.5)


def media_ponderada(values: ArrayLike, weights: ArrayLike) -> float:
    """Media (promedio) ponderada: ``sum(v * w) / sum(w)``.

    Returns
    -------
    float
        El promedio ponderado, o ``nan`` si no hay observaciones válidas.

    Examples
    --------
    >>> media_ponderada([10, 20], [1, 3])
    17.5
    """
    v, w = _limpiar(values, weights)
    if len(v) == 0:
        return float("nan")
    return float(np.sum(v * w) / np.sum(w))


def total_ponderado(values: ArrayLike, weights: ArrayLike, periodos: int = 1) -> float:
    """Total expandido: ``sum(v * w) / periodos``.

    Parameters
    ----------
    periodos : int
        Número de meses apilados. La GEIH es mensual: al juntar 12 meses, la suma
        de los factores es 12 veces la población. Con ``periodos=12`` se obtiene el
        promedio mensual del año. Las tasas y las medias no lo necesitan.

    Examples
    --------
    >>> total_ponderado([1, 0, 1], [100, 200, 300])
    400.0
    """
    if not periodos > 0:
        raise ValueError(f"`periodos` debe ser mayor que 0, se recibió {periodos}")
    v, w = _limpiar(values, weights)
    return float(np.sum(v * w) / periodos)


def proporcion_ponderada(condicion: ArrayLike, weights: ArrayLike) -> float:
    """Porcentaje de la población que cumple una condición (0/1 o booleana).

    Los faltantes de ``condicion`` se excluyen del numerador y del denominador.

    Examples
    --------
    >>> proporcion_ponderada([True, False], [1, 3])
    25.0
    """
    v, w = _limpiar(condicion, weights)
    if not np.isin(v, (0.0, 1.0)).all():
        raise ValueError("`condicion` solo admite 0/1, booleanos o faltantes")
    return media_ponderada(v, w) * 100.0


def varianza_ponderada(values: ArrayLike, weights: ArrayLike) -> float:
    """Varianza poblacional estimada: ``sum(w * (v - media)**2) / sum(w)``.

    Mide la dispersión de la variable en la población. No es la varianza
    muestral de un estimador; para esa, ver :mod:`econ_utils_co.precision`.

    Examples
    --------
    >>> varianza_ponderada([1, 3], [1, 1])
    1.0
    """
    v, w = _limpiar(values, weights)
    if len(v) == 0:
        return float("nan")
    media = np.sum(v * w) / np.sum(w)
    return float(np.sum(w * (v - media) ** 2) / np.sum(w))


def desviacion_ponderada(values: ArrayLike, weights: ArrayLike) -> float:
    """Desviación estándar ponderada (raíz de :func:`varianza_ponderada`).

    Examples
    --------
    >>> desviacion_ponderada([1, 5], [1, 1])
    2.0
    """
    return float(np.sqrt(varianza_ponderada(values, weights)))
