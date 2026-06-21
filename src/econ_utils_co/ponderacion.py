"""Estadística ponderada por factores de expansión.

Funciones puras (NumPy) para calcular cuantiles, mediana y media ponderados
por pesos muestrales — el factor de expansión (FEX) de las encuestas del DANE
y, en general, de cualquier muestra con diseño complejo.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Union

import numpy as np

__all__ = ["cuantil_ponderado", "mediana_ponderada", "media_ponderada"]

# Union (no `|`) para que la asignación funcione en runtime desde Python 3.9.
ArrayLike = Union[Sequence[float], np.ndarray]


def _limpiar(values: ArrayLike, weights: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convierte a array y descarta valores/pesos no finitos o con peso <= 0."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.shape != w.shape:
        raise ValueError(
            f"`values` y `weights` deben tener la misma forma: {v.shape} != {w.shape}"
        )
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return v[mask], w[mask]


def cuantil_ponderado(values: ArrayLike, weights: ArrayLike, q: float) -> float:
    """Cuantil ponderado por acumulación de pesos.

    Calcula el cuantil ``q`` (entre 0 y 1) de ``values`` ponderando cada
    observación por su peso en ``weights``. Es el método estándar para
    estimar percentiles en muestras con factor de expansión.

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
    return float(v[idx][w_cum >= w_cum[-1] * q][0])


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
