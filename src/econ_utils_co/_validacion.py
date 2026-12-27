"""Conversión y validación de entradas, compartidas por los demás módulos."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np

_TEXTO_FALTANTE = {"", ".", "nan", "None", "NA", "<NA>"}


def a_float(x: Any, nombre: str = "x") -> np.ndarray:
    """Convierte listas, arrays y columnas de pandas o Polars a ``float``.

    Los faltantes de cualquier origen (``None``, ``NaN``, ``pd.NA``) y el texto
    vacío o ``"."`` (así vienen en los CSV del DANE) quedan como ``nan``.
    """
    arr = np.asarray(x)
    if arr.dtype.kind in "biuf":
        return arr.astype(float)
    # Texto u objetos: se convierte cada valor distinto una sola vez.
    cache: dict[Any, float] = {}
    salida = np.empty(arr.shape, dtype=float)
    plano = salida.reshape(-1)
    for i, valor in enumerate(arr.reshape(-1).tolist()):
        if valor not in cache:
            texto = str(valor).strip()
            try:
                cache[valor] = float("nan") if texto in _TEXTO_FALTANTE else float(texto)
            except ValueError:
                raise ValueError(f"`{nombre}` tiene un valor no numérico: {valor!r}") from None
        plano[i] = cache[valor]
    return salida


def misma_forma(**arrays: np.ndarray) -> None:
    """Lanza ``ValueError`` si los arrays no tienen todos la misma forma."""
    formas = {nombre: a.shape for nombre, a in arrays.items()}
    if len(set(formas.values())) > 1:
        detalle = ", ".join(f"{n}={f}" for n, f in formas.items())
        raise ValueError(f"Todas las entradas deben tener la misma forma: {detalle}")


def pesos_validos(w: np.ndarray) -> np.ndarray:
    """Pesos con los no finitos o negativos llevados a 0 (no representan a nadie)."""
    return np.where(np.isfinite(w) & (w > 0), w, 0.0)


def codificar(valores: Iterable[Hashable]) -> np.ndarray:
    """Asigna un entero a cada valor distinto; todos los faltantes comparten código."""
    codigos: dict[Hashable, int] = {}
    salida = []
    for v in np.asarray(valores).tolist():
        clave = None if v is None or v != v or str(v) == "<NA>" else v
        salida.append(codigos.setdefault(clave, len(codigos)))
    return np.asarray(salida, dtype=np.int64)
