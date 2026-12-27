"""Error estándar, coeficiente de variación e intervalos con diseño complejo.

Una estimación con factor de expansión necesita su medida de precisión. Este módulo
usa el método que describe la metodología de la GEIH (DSO-GEIH-MET-001, V11):
**conglomerado último** para totales (Hansen, Hurwitz y Madow, 1953) y
**linealización de Taylor** para razones, con intervalos de la normal.

El resultado depende de los estratos y conglomerados que se entreguen. Los
microdatos públicos de la GEIH no incluyen los segmentos de muestreo; usar la
vivienda (``DIRECTORIO``) como conglomerado es una aproximación que tiende a
**subestimar** el error. Sin ``conglomerados``, cada fila se trata como
independiente, lo que lo subestima aún más. No se aplica corrección por finitud.

Los resultados coinciden con los del paquete ``survey`` de R (``svytotal``,
``svymean`` y ``svyratio``).
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from econ_utils_co._validacion import a_float, codificar, misma_forma, pesos_validos

__all__ = [
    "Estimacion",
    "clasificar_cv",
    "estimar_total",
    "estimar_media",
    "estimar_proporcion",
    "estimar_razon",
]


def clasificar_cv(cv: float) -> str:
    """Calidad de una estimación según su coeficiente de variación (en %).

    La metodología de la GEIH llama *excelente* a un CV menor de 5 %, *buena* entre
    5 % y 10 % y *aceptable* entre 10 % y 15 %. Por encima no define una categoría:
    aquí se devuelve ``"poco confiable"``. Si el CV no está definido,
    ``"indeterminada"``.

    Examples
    --------
    >>> clasificar_cv(3.2)
    'excelente'
    """
    if np.isnan(cv):
        return "indeterminada"
    if cv < 5:
        return "excelente"
    if cv <= 10:
        return "buena"
    if cv <= 15:
        return "aceptable"
    return "poco confiable"


@dataclass(frozen=True)
class Estimacion:
    """Estimación puntual con su precisión.

    Attributes
    ----------
    valor, error_estandar : float
        En la misma unidad de la estimación.
    n : int
        Observaciones (sin expandir) que la sustentan.
    confianza : float
        Nivel del intervalo.
    """

    valor: float
    error_estandar: float
    n: int
    confianza: float = 0.95

    @property
    def cv(self) -> float:
        """Coeficiente de variación, en porcentaje (``nan`` si el valor es 0)."""
        if self.valor == 0:
            return float("nan")
        return abs(self.error_estandar / self.valor) * 100.0

    @property
    def margen_error(self) -> float:
        """Semiamplitud del intervalo de confianza."""
        return NormalDist().inv_cdf(0.5 + self.confianza / 2) * self.error_estandar

    @property
    def intervalo(self) -> tuple[float, float]:
        """Límites inferior y superior del intervalo de confianza."""
        return self.valor - self.margen_error, self.valor + self.margen_error

    @property
    def calidad(self) -> str:
        """Lectura del CV; ver :func:`clasificar_cv`."""
        return clasificar_cv(self.cv)


def _codigos(x: Any, n: int, nombre: str) -> np.ndarray:
    """Códigos enteros de una variable o de la combinación de una tupla de variables."""
    partes = x if isinstance(x, tuple) else (x,)
    codigos = np.zeros(n, dtype=np.int64)
    for parte in partes:
        c = codificar(parte)
        if c.shape != (n,):
            raise ValueError(f"`{nombre}` debe tener {n} valores, tiene {len(c)}")
        _, codigos = np.unique(codigos * (c.max(initial=0) + 1) + c, return_inverse=True)
    return codigos


def _varianza(
    z: np.ndarray, estratos: Any, conglomerados: Any, estrato_unico: str
) -> float:
    """Varianza del total de ``z`` (ya expandida) por conglomerado último."""
    if estrato_unico not in ("ajustar", "omitir", "error"):
        raise ValueError("`estrato_unico` debe ser 'ajustar', 'omitir' o 'error'")
    n = len(z)
    h = np.zeros(n, dtype=np.int64) if estratos is None else _codigos(estratos, n, "estratos")
    if conglomerados is None:
        c = np.arange(n)
    else:
        # El conglomerado se anida en su estrato: el mismo código en dos estratos son dos.
        c = _codigos(conglomerados, n, "conglomerados")
        c = np.unique(h * (c.max(initial=0) + 1) + c, return_inverse=True)[1]
    totales = np.bincount(c, weights=z)
    h_c = np.zeros(len(totales), dtype=np.int64)
    h_c[c] = h
    n_h = np.bincount(h_c)
    media_h = np.bincount(h_c, weights=totales) / n_h
    unico = n_h[h_c] == 1
    if len(totales) < 2:  # con un solo conglomerado no hay forma de medir la varianza
        return float("nan")
    if unico.any() and estrato_unico == "error":
        raise ValueError(f"Hay {int(unico.sum())} estratos con un solo conglomerado")
    desvio = totales - media_h[h_c]
    factor = np.ones(len(totales))
    factor[~unico] = n_h[h_c][~unico] / (n_h[h_c][~unico] - 1)
    if estrato_unico == "ajustar":
        desvio[unico] = totales[unico]
    return float(np.sum(factor * desvio**2))


def _estimar(
    y: Any,
    x: Any,
    fex: Any,
    estratos: Any,
    conglomerados: Any,
    dominio: Any,
    escala: float,
    confianza: float,
    estrato_unico: str,
) -> Estimacion:
    """Total de ``y`` (si ``x`` es ``None``) o razón de totales ``y / x``."""
    if not 0 < confianza < 1:
        raise ValueError(f"`confianza` debe estar entre 0 y 1, se recibió {confianza}")
    y, w = a_float(y, "y"), a_float(fex, "fex")
    den = np.ones(y.shape) if x is None else a_float(x, "x")
    d = np.ones(y.shape) if dominio is None else a_float(dominio, "dominio")
    misma_forma(y=y, x=den, fex=w, dominio=d)
    if y.ndim != 1:
        raise ValueError("Las entradas deben ser de una dimensión")
    # Lo que queda fuera del dominio aporta 0, pero sigue en el diseño muestral.
    w = pesos_validos(w)
    dentro = (d == 1) & np.isfinite(y) & np.isfinite(den) & (w > 0)
    w = np.where(dentro, w, 0.0)
    y, den = np.where(dentro, y, 0.0), np.where(dentro, den, 0.0)
    n = int(dentro.sum())
    total_y, total_x = float(np.sum(w * y)), float(np.sum(w * den))
    if x is None:
        valor, z = total_y, w * y
    else:
        if n == 0 or total_x == 0:
            return Estimacion(float("nan"), float("nan"), n, confianza)
        valor = total_y / total_x
        z = w * (y - valor * den) / total_x
    ee = float(np.sqrt(_varianza(z, estratos, conglomerados, estrato_unico)))
    return Estimacion(valor * escala, ee * abs(escala), n, confianza)


def estimar_total(
    y: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Total poblacional ``Σ w·y`` con su error estándar.

    Para un promedio mensual con varios meses apilados, entregue ``fex / meses``.

    Parameters
    ----------
    y : array-like
        Variable por persona (o 0/1 para contar personas).
    fex : array-like
        Factor de expansión.
    estratos, conglomerados : array-like o tupla de array-like, opcional
        Diseño muestral. Una tupla se combina: ``(mes, dpto, area, clase)``.
    dominio : array-like booleano, opcional
        Subpoblación de interés. Use este argumento en lugar de filtrar las filas:
        al filtrar se pierden conglomerados y el error queda mal calculado.
    confianza : float
        Nivel del intervalo.
    estrato_unico : {"ajustar", "omitir", "error"}
        Qué hacer con los estratos de un solo conglomerado: sumar el cuadrado de su
        total sin centrar (conservador, igual que ``lonely.psu = "adjust"`` en R), no
        sumarles varianza, o lanzar un error.

    Examples
    --------
    >>> e = estimar_total([1, 0, 1, 1], [10, 10, 10, 10])
    >>> e.valor, round(e.error_estandar, 6)
    (30.0, 10.0)
    """
    return _estimar(
        y, None, fex, estratos, conglomerados, dominio, 1.0, confianza, estrato_unico
    )


def estimar_media(
    y: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Media ponderada con su error estándar. Parámetros: ver :func:`estimar_total`."""
    unos = np.ones(np.shape(y))
    return _estimar(
        y, unos, fex, estratos, conglomerados, dominio, 1.0, confianza, estrato_unico
    )


def estimar_proporcion(
    condicion: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Porcentaje que cumple una condición 0/1, con su error estándar (en puntos).

    Parámetros: ver :func:`estimar_total`.

    Examples
    --------
    >>> estimar_proporcion([1, 0, 1, 0], [5, 5, 5, 5]).valor
    50.0
    """
    c = a_float(condicion, "condicion")
    if not np.isin(c[np.isfinite(c)], (0.0, 1.0)).all():
        raise ValueError("`condicion` solo admite 0/1, booleanos o faltantes")
    return _estimar(
        c, np.ones(c.shape), fex, estratos, conglomerados, dominio, 100.0, confianza,
        estrato_unico,
    )  # fmt: skip


def estimar_razon(
    numerador: Any,
    denominador: Any,
    fex: Any,
    *,
    estratos: Any = None,
    conglomerados: Any = None,
    dominio: Any = None,
    escala: float = 1.0,
    confianza: float = 0.95,
    estrato_unico: str = "ajustar",
) -> Estimacion:
    """Razón de dos totales, ``escala × Σ w·y / Σ w·x``, con su error estándar.

    Con ``escala=100`` da las tasas del mercado laboral: la de desempleo es la razón
    entre desocupados y fuerza de trabajo, ambos 0/1 y sin faltantes. Una fila con
    faltante en cualquiera de las dos variables se excluye de la estimación.
    Los demás parámetros están en :func:`estimar_total`.

    Examples
    --------
    >>> desocupado, ft = [1, 0, 0, 0], [1, 1, 0, 0]
    >>> estimar_razon(desocupado, ft, [10, 30, 20, 20], escala=100).valor
    25.0
    """
    return _estimar(
        numerador, denominador, fex, estratos, conglomerados, dominio, escala, confianza,
        estrato_unico,
    )  # fmt: skip
